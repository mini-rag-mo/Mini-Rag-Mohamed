import tempfile
import os
import edge_tts
from groq import Groq
from helpers.config import get_settings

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

async def text_to_speech(text: str, voice_id: str = "pNInz6obpgDQGcFmaJgB") -> bytes:
    import httpx, os
    
    settings = get_settings()
    api_key = settings.ELEVENLABS_API_KEY
    if api_key:
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                    headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                    json={"text": text, "model_id": "eleven_monolingual_v1"},
                    timeout=30.0
                )
                response.raise_for_status()
                return response.content
        except Exception as e:
            print(f"⚠️ ElevenLabs failed ({e}), falling back to Edge-TTS...")
    
    # Fallback to free Edge-TTS
    import edge_tts
    communicate = edge_tts.Communicate(text, "en-US-JennyNeural")
    audio_chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
    return b"".join(audio_chunks)