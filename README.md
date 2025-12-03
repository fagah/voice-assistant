# Voice Assistant Pipeline

This project records a short voice command, transcribes it with Groq Whisper, enriches the prompt with context retrieved from Qdrant, answers with a Groq LLM, and reads the reply aloud via Groq TTS (falls back to gTTS if needed). Use this guide to bring the assistant up on a fresh workstation or server.

## 1. Prerequisites

- **Python** 3.10+ with `pip`.
- **PortAudio** runtime (required by `sounddevice`). On Windows install the universal binary, on Linux install `portaudio19-dev`, on macOS install `portaudio` via Homebrew.
- **Qdrant** instance reachable from the machine. A quick option is `docker run -p 6333:6333 qdrant/qdrant`.
- **Groq** account and API key with access to `whisper-large-v3-turbo`, `llama-3.3-70b-versatile`, and Play.ai TTS models.
- **OpenAI** API key with access to `text-embedding-3-large` (used to query Qdrant).

## 2. Clone and Install

```bash
git clone <repo-url> voice-assistant
cd voice-assistant
python -m venv .venv
.venv\Scripts\activate  # PowerShell
# source .venv/bin/activate  # macOS/Linux
pip install --upgrade pip
pip install -r requirements.txt
```

If you run the assistant on a headless server, confirm the sound device driver can access a microphone. For remote execution, forward audio input or pre-record `input.wav`.

## 3. Configure Environment

Create a `.env` file at the project root:

```
GROQ_API_KEY=...
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION_NAME=citizen-laws
OPENAI_API_KEY=...
```

- `QDRANT_COLLECTION_NAME` must match an existing collection that was indexed with `text-embedding-3-large` and contains a `text` payload field. Adjust `qdrant_rag.py` if your schema differs.
- Never commit real API keys; keep `.env` private (already covered in `.gitignore`).

## 4. Prepare Qdrant Data

This repo assumes the collection already exists. If you need to populate it:

1. Start Qdrant (`docker`, managed service, etc.).
2. Create the collection using the same embedding model (`text-embedding-3-large`).
3. Upsert your domain documents with a payload field named `text`.

Use [`qdrant_client`](https://github.com/qdrant/qdrant-client) scripts or the Qdrant UI for ingestion.

## 5. Run the Assistant

```bash
python run.py
```

Pipeline steps:

1. `sounddevice` records 10 seconds of mono audio at 16 kHz into `input.wav`.
2. Groq Whisper transcribes the audio.
3. `QdrantRAG` retrieves up to 3 similar chunks to build extra context.
4. Groq LLM generates a short driving-friendly answer.
5. Groq Play.ai generates `response_tts.mp3`; if that fails, gTTS is used instead.

The transcript, answer, and RAG snippets are printed in the console. Play `response_tts.mp3` to hear the reply.

## 6. Troubleshooting

- **Missing audio device**: Ensure PortAudio is installed and the process has microphone permissions. On servers, consider copying a prerecorded `input.wav`.
- **Groq errors**: Check `GROQ_API_KEY`, confirm the account has quota, and verify the selected model IDs still exist.
- **OpenAI embedding errors**: Make sure the OpenAI key is active and the account has access to `text-embedding-3-large`.
- **Qdrant not reachable**: Confirm host/port firewall rules and that the collection name matches.
- **gTTS fallback failure**: gTTS requires outbound HTTPS access to Google; if blocked, stick to Groq TTS or another offline engine.

## 7. Next Steps

- Adjust `RECORD_SECONDS`, `LANG_TTS`, or model names in `run.py` to fit your use case.
- Extend `QdrantRAG` with your own ingestion pipeline so you can refresh the knowledge base automatically.

Happy hacking!
