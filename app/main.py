
import base64
import os
import secrets
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import pyttsx3
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import settings
from app.agent import graph


ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="Medical Agent Educational API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Conversation-ID"]
)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


# --------------------------------------------------
# Request models
# --------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(
        default_factory=list,
        max_length=10
    )
    image_data: str | None = None


# --------------------------------------------------
# Authentication
# --------------------------------------------------

def auth(authorization: str | None):
    if settings.api_token and not secrets.compare_digest(
        authorization or "",
        f"Bearer {settings.api_token}"
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid API token"
        )


# --------------------------------------------------
# Faster-Whisper: cached local speech recognition
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_whisper_model():
    print("Loading Faster-Whisper model...", flush=True)

    return WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )


# --------------------------------------------------
# pyttsx3: local text-to-speech
# A single worker keeps Windows speech-engine calls
# on the same thread.
# --------------------------------------------------

speech_executor = ThreadPoolExecutor(max_workers=1)


def generate_speech_file(text: str, audio_path: str):
    engine = pyttsx3.init()

    try:
        engine.save_to_file(text, audio_path)
        engine.runAndWait()
    finally:
        engine.stop()


# --------------------------------------------------
# Gemini: image description
# --------------------------------------------------

def inspect_image(data: str | None):
    if not data:
        return ""

    try:
        header, payload = data.split(",", 1)
        mime = header.split(";")[0].split(":")[1]

        raw = base64.b64decode(
            payload,
            validate=True
        )

        if (
            mime not in ("image/jpeg", "image/png", "image/webp")
            or len(raw) > 5_000_000
        ):
            raise ValueError(
                "Only JPEG/PNG/WebP images under 5MB are supported"
            )

    except (ValueError, IndexError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}"
        )

    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=503,
            detail="Set GEMINI_API_KEY in .env to use image analysis"
        )

    try:
        client = genai.Client(
            api_key=settings.gemini_api_key
        )

        result = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                (
                    "Describe only objectively visible "
                    "medical-relevant features. "
                    "Do not diagnose, estimate severity, "
                    "or assert absence of illness. "
                    "If the image is unclear, say so."
                ),
                types.Part.from_bytes(
                    data=raw,
                    mime_type=mime
                )
            ]
        )

        return result.text or ""

    except HTTPException:
        raise

    except Exception as exc:
        print("Gemini image error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Image analysis is currently unavailable"
        )


# --------------------------------------------------
# Home page
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home():
    return (
        ROOT / "templates" / "index.html"
    ).read_text(encoding="utf-8")


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "configured": bool(settings.pinecone_api_key),
        "vision": bool(settings.gemini_api_key)
    }


# --------------------------------------------------
# Chat endpoint
# --------------------------------------------------

@app.post("/api/chat")
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(
        default=None,
        alias="X-Conversation-ID"
    )
):
    auth(authorization)

    if not settings.pinecone_api_key:
        raise HTTPException(
            status_code=503,
            detail="Set PINECONE_API_KEY in .env"
        )

    history = [
        item
        for item in payload.history
        if (
            item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        )
    ][:10]

    # Reuse the same LangGraph thread for this conversation.
    thread_id = conversation_id or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        observation = inspect_image(payload.image_data)

        state = graph.invoke(
            {
                "question": payload.message,
                "history": history,
                "image_description": observation,
                "kb": [],
                "web": [],
                "answer": "",
                "route": ""
            },
            config=config
        )

        sources = (
            [
                {
                    "type": "pdf",
                    "page": item["page"],
                    "score": item["score"]
                }
                for item in state.get("kb", [])
            ]
            +
            [
                {
                    "type": "web",
                    "url": item["url"],
                    "title": item["title"]
                }
                for item in state.get("web", [])
            ]
        )

        tools_used = ["pinecone"]

        if (
            state.get("route") == "web"
            and settings.tavily_api_key
        ):
            tools_used.append("tavily")

        if observation:
            tools_used.append("vision")

        return {
            "answer": state["answer"],
            "sources": sources,
            "tools": tools_used,
            "conversation_id": thread_id
        }

    except HTTPException:
        raise

    except Exception as exc:
        print("Chat error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail=(
                "AI service failed. Check server logs, "
                "credentials, Pinecone index, and connectivity."
            )
        )


# --------------------------------------------------
# Speech-to-text endpoint: Faster-Whisper
# --------------------------------------------------

@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None)
):
    auth(authorization)

    data = await file.read(10_000_001)

    if len(data) > 10_000_000:
        raise HTTPException(
            status_code=413,
            detail="Audio exceeds 10 MB"
        )

    if not data:
        raise HTTPException(
            status_code=400,
            detail="Empty audio file"
        )

    audio_path = None

    try:
        # Save the browser's WebM recording to a temporary file.
        with tempfile.NamedTemporaryFile(
            suffix=".webm",
            delete=False
        ) as temp:
            temp.write(data)
            audio_path = temp.name

        model = get_whisper_model()

        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True
        )

        transcription = " ".join(
            segment.text.strip()
            for segment in segments
        )

        return {
            "text": transcription
        }

    except Exception as exc:
        print("Transcription error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Speech transcription unavailable"
        )

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


# --------------------------------------------------
# Text-to-speech endpoint: pyttsx3
# --------------------------------------------------

@app.post("/api/speak")
def speak(
    payload: dict,
    authorization: str | None = Header(default=None)
):
    auth(authorization)

    text = str(payload.get("text", "")).strip()[:3000]

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Missing text"
        )

    audio_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp:
            audio_path = temp.name

        # Run speech generation on the dedicated worker thread.
        speech_executor.submit(
            generate_speech_file,
            text,
            audio_path
        ).result()

        with open(audio_path, "rb") as audio_file:
            speech = audio_file.read()

        if not speech:
            raise RuntimeError("Generated audio file is empty")

        return Response(
            content=speech,
            media_type="audio/wav"
        )

    except Exception as exc:
        print("Speech error:", repr(exc), flush=True)

        raise HTTPException(
            status_code=502,
            detail="Speech synthesis unavailable"
        )

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
