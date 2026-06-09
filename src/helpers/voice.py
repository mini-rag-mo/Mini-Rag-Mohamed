import tempfile
import os
import edge_tts
from groq import Groq

async def transcribe_audio(audio_bytes: bytes, api_key: str) -> str:
    """Free STT via Groq Whisper"""
    client = Groq(api_key=api_key)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    
    try:
        with open(tmp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=f,
                response_format="text"
            )
        return transcription.strip()
    finally:
        os.unlink(tmp_path)

async def text_to_speech(text: str) -> bytes:
    """Free high-quality TTS via HuggingFace Inference API (Kokoro-82M)"""
    from huggingface_hub import AsyncInferenceClient
    
    client = AsyncInferenceClient()
    try:
        response = await client.text_to_speech(
            text=text,
            model="microsoft/speecht5_tts"
        )
        return response
    except Exception as e:
        print(f"⚠️ Kokoro failed ({e}), falling back to Edge-TTS...")
        # Fallback to Edge-TTS if HF Inference API is rate-limited
        import edge_tts
        communicate = edge_tts.Communicate(text, "en-US-JennyNeural")
        audio_chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
        return b"".join(audio_chunks)