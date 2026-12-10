# MedGuide AI – Agentic Medical Assistant

MedGuide AI is an AI-powered medical information assistant designed to help users understand medical topics through conversational interactions. It combines locally hosted language models, retrieval-augmented generation (RAG), web search, image analysis, and voice interaction in a single application.

The system uses an agent-based workflow to retrieve relevant medical information, decide when additional web research is needed, and generate context-aware responses.

> **Disclaimer:** MedGuide AI is an educational and informational tool, not a substitute for professional medical advice, diagnosis, or treatment. It does not provide confirmed diagnoses or prescribe medication.

## Features

- **Medical Question Answering:** Ask medical questions using natural language.
- **Retrieval-Augmented Generation (RAG):** Retrieves relevant information from a medical reference document using semantic search.
- **Agentic Workflow:** Uses LangGraph to coordinate retrieval, routing, optional web search, and response generation.
- **Web Search:** Uses Tavily to retrieve additional information when the knowledge base does not provide sufficient information or when current guidance is required.
- **Image Analysis:** Accepts medical images for AI-assisted visual observations using Google Gemini.
- **Voice Input:** Converts spoken questions into text using Faster-Whisper.
- **Text-to-Speech:** Reads generated responses aloud using pyttsx3, with playback controls.
- **Conversation Memory:** Maintains conversation context using SQLite and LangGraph checkpointing.
- **Application Authentication:** Uses an application access token to authenticate API requests.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Agent Framework | LangGraph |
| Chat Model | Ollama – Llama 3.2 |
| Embedding Model | Ollama – nomic-embed-text |
| Vector Database | Pinecone |
| Web Search | Tavily |
| Image Analysis | Google Gemini API |
| Speech-to-Text | Faster-Whisper |
| Text-to-Speech | pyttsx3 |
| Conversation Persistence | SQLite |
| Frontend | HTML, CSS, JavaScript |

## System Architecture

1. The user submits a medical question through the web interface, optionally with an image or voice input.
2. Voice input is transcribed using Faster-Whisper.
3. The FastAPI backend forwards the question to the LangGraph workflow.
4. The retrieval component generates embeddings using Ollama and searches the Pinecone knowledge base.
5. The routing component determines whether additional web research is required.
6. Tavily retrieves external information when necessary.
7. Ollama's Llama 3.2 generates the final response using the retrieved context.
8. The response is displayed in the interface and can optionally be converted into speech.
9. SQLite stores LangGraph conversation checkpoints.

## Project Structure

```text
Medical_Agentic-Chatbot/
│
├── app/
│   ├── main.py
│   ├── agent.py
│   ├── config.py
│   └── knowledge.py
│
├── data/
│   └── medical_book.pdf
│
├── static/
│   ├── app.js
│   └── style.css
│
├── templates/
│   └── index.html
│
├── ingest.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Prerequisites

Before running the application, install:

- Python (Python 3.10 recommended)
- Git
- Ollama
- A Pinecone account and API key
- A Google Gemini API key
- A Tavily API key

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Medical_Agentic-Chatbot
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv medical
medical\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Set up Ollama

Install Ollama and download the required models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Make sure Ollama is running before starting the application.

The models are hosted locally, so chat generation and embedding generation do not require OpenAI API credits.

### 5. Configure environment variables

Create a `.env` file in the project root.

Add the following configuration:

```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
TAVILY_API_KEY=your_tavily_api_key

PINECONE_INDEX=medical-agent-nomic

API_TOKEN=your_application_access_token
```

Replace the placeholder values with your actual credentials.

**Important:**
- `API_TOKEN` is the application access token used to authenticate users accessing the application.
- Gemini, Pinecone, and Tavily credentials are used by their respective services.
- Never upload your `.env` file or expose API keys in your repository.

### 6. Configure Pinecone

Create a Pinecone index with the following configuration:

| Setting | Value |
|---|---|
| Index name | `medical-agent-nomic` |
| Dimensions | `768` |
| Metric | Cosine |
| Namespace | `medical` |
| Text field | `chunk_text` |
| Vector field | `vector` |

Ensure the index configuration matches the application and ingestion pipeline.

### 7. Prepare the medical knowledge base

Place the medical reference PDF in the location expected by the ingestion script.

Run the ingestion script:

```bash
python ingest.py
```

The ingestion process prepares document chunks, generates embeddings using `nomic-embed-text`, and stores them in Pinecone.

**Note:** The current reference document is the Gale Encyclopedia of Medicine (2002), Volume 1 (A–B). It is a historical reference and does not cover every medical topic. Current medical guidance should be checked against reliable, up-to-date sources.

## Running the Application

Start the FastAPI server from the project root:

```bash
uvicorn app.main:app --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

Enter your application access token in the interface when prompted.

## Security and Limitations

- API credentials should be stored in environment variables.
- The application access token should not be shared publicly.
- Medical responses are AI-generated and may contain inaccuracies.
- Retrieved historical information should not be treated as current clinical guidance.
- Image analysis provides observations, not confirmed diagnoses.
- Web search availability depends on valid Tavily credentials.
- Image analysis requires a valid Gemini API key.
- Local model performance depends on available system resources.

## Future Improvements

- Improve retrieval accuracy and document coverage.
- Expand the medical knowledge base with reliable and updated sources.
- Improve multilingual voice interaction.
- Enhance medical response evaluation and safety guardrails.
- Improve conversation management and user experience.

---

**MedGuide AI**  
An agentic approach to accessible medical information.