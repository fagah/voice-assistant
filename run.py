import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS
import sounddevice as sd
from scipy.io.wavfile import write as wav_write

from qdrant_rag import QdrantRAG, RetrievedChunk


# ───────────────── CONFIG GLOBALE ─────────────────

load_dotenv()  # Charge les variables depuis .env

AUDIO_PATH = "input.wav"              # Fichier audio intermédiaire
OUTPUT_TTS_FILE = "response_tts.mp3"  # Fichier audio de réponse

ASR_MODEL = "whisper-large-v3-turbo"          # Modèle ASR Groq
LLM_MODEL = "llama-3.3-70b-versatile"         # Modèle LLM Groq
LANG_TTS = "fr"                               # Langue du TTS (gTTS)
SAMPLE_RATE = 16000                           # 16 kHz pour la voix
RECORD_SECONDS = 10                           # Durée d'enregistrement

QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME")
RAG_TOP_K = 3


# ───────────────── DATA CLASSES ─────────────────

@dataclass
class PipelineResult:
    transcript: str
    llm_reply: str
    tts_file: str
    rag_chunks: list[RetrievedChunk] | None = None


# ───────────────── HELPER GROQ ─────────────────

def get_groq_client() -> Groq:
    """
    Initialise le client Groq à partir de la variable d'env GROQ_API_KEY.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY n'est pas définie dans le fichier .env")
    return Groq(api_key=api_key)


# ───────────────── ENREGISTREMENT AUDIO ─────────────────

def record_audio_to_wav(path: str, duration: int = RECORD_SECONDS, samplerate: int = SAMPLE_RATE) -> str:
    """
    Enregistre le micro pendant `duration` secondes et sauvegarde en WAV.
    """
    print(f"🎙️ Enregistrement... Parle maintenant pendant {duration} secondes.")
    print("(Silence dans 3… 2… 1…)")
    time.sleep(1)

    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()  # Attend la fin de l'enregistrement

    wav_write(path, samplerate, audio)
    print(f"✅ Enregistrement terminé. Fichier sauvegardé : {path}")
    return path


# ───────────────── ASR (WHISPER GROQ) ─────────────────

def transcribe_audio(client: Groq, audio_path: str) -> str:
    """
    Envoie un fichier audio à Groq Whisper pour transcription.
    Retourne le texte transcrit.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Fichier audio introuvable : {audio_path}")

    print("⏳ Envoi du fichier audio à Whisper (ASR)...")

    with open(audio_path, "rb") as f:
        transcription = client.audio.transcriptions.create(
            file=f,
            model=ASR_MODEL,
            response_format="json",
            temperature=0.0,
        )

    text = getattr(transcription, "text", None)
    if not text:
        raise RuntimeError(f"Aucun texte dans la transcription : {transcription}")

    print("📝 Transcription reçue.")
    return text.strip()


# ───────────────── RAG (QDRANT) ─────────────────

def get_rag_client() -> QdrantRAG:
    """
    Initialise le client Qdrant pour la couche RAG.
    """
    if not QDRANT_COLLECTION_NAME:
        raise RuntimeError("QDRANT_COLLECTION_NAME n'est pas défini dans le .env")
    return QdrantRAG(collection_name=QDRANT_COLLECTION_NAME)


def retrieve_rag_chunks(rag_client: QdrantRAG, query: str, limit: int = RAG_TOP_K) -> list[RetrievedChunk]:
    """
    Récupère les passages les plus proches dans Qdrant et affiche un aperçu.
    """
    print("📚 Recherche du contexte RAG...")
    chunks = rag_client.retrieve(query=query, limit=limit) or []

    if not chunks:
        print("ℹ️ Aucun passage pertinent trouvé dans Qdrant.")
        return []

    for idx, chunk in enumerate(chunks, 1):
        snippet = chunk.text.replace("\n", " ").strip()
        if len(snippet) > 120:
            snippet = snippet[:117] + "..."
        print(f"[{idx}] score={chunk.score:.3f} | {snippet}")

    return chunks


def format_rag_context(chunks: list[RetrievedChunk]) -> str:
    """
    Concatène les passages RAG pour les injecter dans le prompt du LLM.
    """
    if not chunks:
        return ""

    formatted = []
    for idx, chunk in enumerate(chunks, 1):
        formatted.append(f"[Passage {idx}] {chunk.text}")
    return "\n\n".join(formatted)


# ───────────────── LLM (CHAT COMPLETION GROQ) ─────────────────

def ask_llm(client: Groq, user_text: str, rag_context: str | None = None) -> str:
    """
    Envoie le texte transcrit à un LLM Groq et récupère la réponse.
    """
    print("🤖 Envoi de la transcription au LLM...")

    message_list = [
        {
            "role": "system",
            "content": (
                "Tu es un assistant vocal embarqué dans une voiture. "
                "Réponds de façon courte, naturelle et adaptée à la conduite."
            ),
        }
    ]

    if rag_context:
        message_list.append(
            {
                "role": "system",
                "content": (
                    "Voici des extraits pertinents issus de ta base de connaissances. "
                    "Utilise ces informations pour répondre avec précision :\n"
                    f"{rag_context}"
                ),
            }
        )

    message_list.append({"role": "user", "content": user_text})

    completion = client.chat.completions.create(
        model=LLM_MODEL,
        messages=message_list,
        temperature=0.2,
        max_tokens=256,
    )

    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError(f"Aucun contenu dans la réponse du LLM : {completion}")
    
    reply = content.strip()
    print("💬 Réponse du LLM reçue.")
    return reply


# ───────────────── TTS (gTTS) ─────────────────

def text_to_speech(text: str, outfile: str, lang: str = LANG_TTS) -> str:
    """
    Convertit le texte en audio via gTTS et sauvegarde dans un fichier MP3.
    """
    print("🔊 Conversion de la réponse en audio (TTS)...")
    tts = gTTS(text=text, lang=lang)
    tts.save(outfile)
    print(f"✅ Fichier audio généré : {outfile}")
    return outfile

def tts_with_groq_playai(client: Groq, text: str, outfile: str = "response_tts.mp3") -> str:
    """
    Utilise le TTS hébergé par Groq (Play.ai) pour générer une voix naturelle.
    Adapter les champs 'model', 'voice', 'format' selon la doc Groq.
    """
    print("🔊 Conversion de la réponse en audio via Groq TTS (Play.ai)...")

    # ⚠️ Adapte model / voice / format en fonction de ce que tu vois dans la doc Groq.
    response = client.audio.speech.create(
        model="play-ai-tts",          # par ex. "play-ai-tts" ou un autre id de modèle
        voice="Aaliyah-PlayAI",              # ou une autre voix si disponible
        response_format="mp3",                 # "mp3" / "wav" / etc. selon l'API
        input=text,
    )

    # Selon la manière dont Groq renvoie les données audio, tu auras soit:
    # - response.audio (bytes)
    # - response.data (list) etc.
    # Je pars sur une version générique où `response.audio` contient le binaire.

    audio_bytes = getattr(response, "audio", None)
    if audio_bytes is None:
        # fallback: certains SDK renvoient directement des bytes
        audio_bytes = bytes(response)

    with open(outfile, "wb") as f:
        f.write(audio_bytes)

    print(f"✅ Fichier audio généré via Groq TTS : {outfile}")
    return outfile


# ───────────────── PIPELINE COMPLET ─────────────────

def run_voice_pipeline() -> PipelineResult:
    """
    Pipeline complet :
      1. Enregistrer audio
      2. Transcrire via Whisper Groq
      3. Chercher le contexte RAG dans Qdrant
      4. Envoyer transcript + contexte au LLM
      5. Générer TTS
    """
    client = get_groq_client()
    rag_client = get_rag_client()

    # 1) Enregistrement micro
    record_audio_to_wav(AUDIO_PATH, RECORD_SECONDS, SAMPLE_RATE)

    # 2) ASR
    transcript = transcribe_audio(client, AUDIO_PATH)
    print("📝 Transcript :")
    print(transcript)
    print("-" * 60)

    # 3) RAG
    rag_chunks = retrieve_rag_chunks(rag_client, transcript, RAG_TOP_K)
    rag_context = format_rag_context(rag_chunks)
    print("-" * 60)

    # 4) LLM
    llm_reply = ask_llm(client, transcript, rag_context)
    print("💬 Réponse LLM :")
    print(llm_reply)
    print("-" * 60)

    # 5) TTS
    try:
        tts_file = tts_with_groq_playai(client, llm_reply, OUTPUT_TTS_FILE)
    except Exception as tts_error:
        print(f"Warning: Groq TTS failed ({tts_error}), falling back to gTTS.")
        tts_file = text_to_speech(llm_reply, OUTPUT_TTS_FILE, LANG_TTS)

    return PipelineResult(
        transcript=transcript,
        llm_reply=llm_reply,
        tts_file=tts_file,
        rag_chunks=rag_chunks,
    )


# ───────────────── MAIN ─────────────────

def main():
    try:
        result = run_voice_pipeline()
        print("\n✨ RÉSUMÉ DU PIPELINE ✨")
        print(f"Texte reconnu : {result.transcript}")
        print(f"Réponse LLM   : {result.llm_reply}")
        print(f"Audio réponse : {result.tts_file}")
        if result.rag_chunks:
            print("\nPassages RAG retenus :")
            for idx, chunk in enumerate(result.rag_chunks, 1):
                print(f"[{idx}] score={chunk.score:.3f}")
        print("\nTu peux ouvrir le fichier MP3 pour écouter la réponse.")
    except Exception as e:
        print(f"❌ Erreur dans le pipeline : {e}")


if __name__ == "__main__":
    main()
