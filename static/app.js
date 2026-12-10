
const $ = id => document.getElementById(id);

let history = [];
let imageData = null;
let recorder = null;
let audioChunks = [];
let cameraStream = null;
let lastAnswer = "";
let conversationId = null;

// Speech playback state
let currentAudio = null;
let speechAbortController = null;
let currentAudioUrl = null;


const headers = () => {
    const h = {};
    const token = $("token").value.trim();

    if (token) {
        h.Authorization = `Bearer ${token}`;
    }

    return h;
};


// --------------------------------------------------
// Chat message display
// --------------------------------------------------

function bubble(text, kind = "bot", sources = []) {
    const el = document.createElement("article");

    el.className = kind;
    el.textContent = text;

    if (sources.length) {
        const sourceElement = document.createElement("div");

        sourceElement.className = "sources";

        sourceElement.textContent =
            "Sources: " +
            sources.slice(0, 8).map(item =>
                item.type === "pdf"
                    ? `PDF page ${item.page}`
                    : item.url
            ).join(" | ");

        el.appendChild(sourceElement);
    }

    $("messages").appendChild(el);
    $("messages").scrollTop = $("messages").scrollHeight;

    return el;
}


// --------------------------------------------------
// Server health check
// --------------------------------------------------

async function check() {
    try {
        const response = await fetch("/api/health");
        const data = await response.json();

        if (data.configured) {
            $("status").textContent = data.vision
                ? "● Connected"
                : "● Connected (image analysis unavailable)";
        } else {
            $("status").textContent = "⚠ Configure API keys";
        }

    } catch {
        $("status").textContent = "● Server offline";
    }
}

check();


// --------------------------------------------------
// Image upload
// --------------------------------------------------

function setImage(file) {
    if (!file) return;

    if (
        !["image/png", "image/jpeg", "image/webp"].includes(file.type)
        || file.size > 5e6
    ) {
        alert("Use PNG/JPEG/WebP under 5MB");
        return;
    }

    const reader = new FileReader();

    reader.onload = () => {
        imageData = reader.result;

        $("thumbnail").src = imageData;
        $("preview").hidden = false;
    };

    reader.readAsDataURL(file);
}

$("image").addEventListener("change", event => {
    setImage(event.target.files[0]);
});

$("remove").onclick = () => {
    imageData = null;
    $("preview").hidden = true;
    $("image").value = "";
};


// --------------------------------------------------
// Chat submission
// --------------------------------------------------

$("chatForm").addEventListener("submit", async event => {
    event.preventDefault();

    const message = $("message").value.trim();

    if (!message) return;

    const prior = history.slice(-8);

    bubble(message, "user");

    $("message").value = "";
    $("send").disabled = true;

    const pending = bubble("Thinking…");

    try {
        const response = await fetch("/api/chat", {
            method: "POST",

            headers: {
                ...headers(),
                "Content-Type": "application/json",

                ...(conversationId
                    ? { "X-Conversation-ID": conversationId }
                    : {})
            },

            body: JSON.stringify({
                message,
                history: prior,
                image_data: imageData
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Request failed");
        }

        conversationId = data.conversation_id;

        pending.textContent = data.answer;

        lastAnswer = data.answer;

        if (data.sources?.length) {
            const sourceElement = document.createElement("div");

            sourceElement.className = "sources";

            sourceElement.textContent =
                "Sources: " +
                data.sources.slice(0, 8).map(item =>
                    item.type === "pdf"
                        ? `PDF page ${item.page}`
                        : item.url
                ).join(" | ");

            pending.appendChild(sourceElement);
        }

        history.push(
            { role: "user", content: message },
            { role: "assistant", content: data.answer }
        );

        $("remove").click();

    } catch (error) {
        pending.textContent = "Error: " + error.message;

    } finally {
        $("send").disabled = false;

        $("messages").scrollTop = $("messages").scrollHeight;
    }
});


// --------------------------------------------------
// Voice recording and transcription
// --------------------------------------------------

$("mic").onclick = async () => {

    if (recorder && recorder.state === "recording") {
        recorder.stop();
        $("mic").textContent = "🎤 Voice";
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: true
        });

        audioChunks = [];

        recorder = new MediaRecorder(stream);

        recorder.ondataavailable = event => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        recorder.onstop = async () => {

            stream.getTracks().forEach(track => track.stop());

            const blob = new Blob(audioChunks, {
                type: recorder.mimeType || "audio/webm"
            });

            const formData = new FormData();

            formData.append("file", blob, "voice.webm");

            $("mic").disabled = true;

            try {
                const response = await fetch("/api/transcribe", {
                    method: "POST",
                    headers: headers(),
                    body: formData
                });

                const output = await response.json();

                if (!response.ok) {
                    throw new Error(
                        output.detail || "Transcription failed"
                    );
                }

                $("message").value = output.text;

            } catch (error) {
                alert(error.message);

            } finally {
                $("mic").disabled = false;
            }
        };

        recorder.start();

        $("mic").textContent = "⏹ Stop recording";

    } catch (error) {
        alert("Microphone unavailable: " + error.message);
    }
};


// --------------------------------------------------
// Text-to-speech playback
// Supports stopping and restarting speech
// --------------------------------------------------

function resetSpeechButton() {
    $("listen").disabled = false;
    $("listen").textContent = "🔊 Listen";
}


function stopSpeech() {

    // Cancel speech generation if it is still running.
    if (speechAbortController) {
        speechAbortController.abort();
        speechAbortController = null;
    }

    // Stop currently playing audio.
    if (currentAudio) {
        currentAudio.pause();
        currentAudio.currentTime = 0;

        currentAudio.onended = null;
        currentAudio.onerror = null;

        currentAudio = null;
    }

    // Release the temporary audio URL.
    if (currentAudioUrl) {
        URL.revokeObjectURL(currentAudioUrl);
        currentAudioUrl = null;
    }

    resetSpeechButton();
}


$("listen").onclick = async () => {

    // If speech is generating or playing, stop it.
    if (speechAbortController || currentAudio) {
        stopSpeech();
        return;
    }

    if (!lastAnswer) {
        alert("Ask a question first");
        return;
    }

    const controller = new AbortController();

    speechAbortController = controller;

    $("listen").disabled = false;
    $("listen").textContent = "⏹ Stop";

    try {
        const response = await fetch("/api/speak", {
            method: "POST",

            headers: {
                ...headers(),
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                text: lastAnswer
            }),

            signal: controller.signal
        });

        if (!response.ok) {
            let errorMessage = "Speech unavailable";

            try {
                const errorData = await response.json();
                errorMessage = errorData.detail || errorMessage;
            } catch {}

            throw new Error(errorMessage);
        }

        const audioBlob = await response.blob();

        // Ignore results from a cancelled request.
        if (
            speechAbortController !== controller ||
            controller.signal.aborted
        ) {
            return;
        }

        currentAudioUrl = URL.createObjectURL(audioBlob);

        currentAudio = new Audio(currentAudioUrl);

        const audioBeingPlayed = currentAudio;
        const urlBeingPlayed = currentAudioUrl;

        const finishPlayback = () => {

            if (currentAudio === audioBeingPlayed) {
                currentAudio = null;
            }

            if (currentAudioUrl === urlBeingPlayed) {
                URL.revokeObjectURL(urlBeingPlayed);
                currentAudioUrl = null;
            }

            if (!speechAbortController && !currentAudio) {
                resetSpeechButton();
            }
        };

        audioBeingPlayed.onended = finishPlayback;

        audioBeingPlayed.onerror = () => {
            finishPlayback();
            alert("Could not play the generated audio.");
        };

        speechAbortController = null;

        await audioBeingPlayed.play();

    } catch (error) {

        if (error.name !== "AbortError") {
            alert(error.message);
        }

        if (speechAbortController === controller) {
            speechAbortController = null;
        }

        if (!currentAudio) {
            resetSpeechButton();
        }
    }
};


// --------------------------------------------------
// Camera
// --------------------------------------------------

$("camera").onclick = async () => {
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                facingMode: "environment"
            }
        });

        $("video").srcObject = cameraStream;

        $("video").hidden = false;
        $("cameraActions").hidden = false;

    } catch (error) {
        alert("Camera unavailable: " + error.message);
    }
};


// --------------------------------------------------
// Close camera
// --------------------------------------------------

$("closeCamera").onclick = () => {

    cameraStream?.getTracks().forEach(track => track.stop());

    cameraStream = null;

    $("video").hidden = true;
    $("cameraActions").hidden = true;
};


// --------------------------------------------------
// Capture camera image
// --------------------------------------------------

$("snap").onclick = () => {

    const video = $("video");
    const canvas = $("canvas");

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    canvas.getContext("2d").drawImage(
        video,
        0,
        0
    );

    canvas.toBlob(blob => {

        if (!blob) {
            alert("Could not capture image");
            return;
        }

        setImage(
            new File(
                [blob],
                "camera.jpg",
                { type: "image/jpeg" }
            )
        );

    }, "image/jpeg", 0.85);

    $("closeCamera").click();
};
