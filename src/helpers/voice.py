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

async def text_to_speech(text: str, voice_id: str = "pNInz6obpgDQGcFmaJgB") -> bytes:
    """High-quality TTS via ElevenLabs free tier"""
    import httpx
    
    api_key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        raise ValueError("ELEVENLABS_API_KEY not set")
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={
                "text": text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.8}
            },
            timeout=30.0
        )
        response.raise_for_status()
        return response.content