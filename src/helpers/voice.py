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

async def text_to_speech(text: str, voice: str = "en-US-JennyNeural") -> bytes:
    """Free TTS via Edge-TTS (no API key needed)"""
    communicate = edge_tts.Communicate(text, voice)
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes