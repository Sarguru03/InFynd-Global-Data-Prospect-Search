import logging
import speech_recognition as sr

logger = logging.getLogger(__name__)
r = sr.Recognizer()

def transcribe_local(audio_path):
    """Transcribe audio using the free Google Web Speech API"""
    # Verify file exists? Assumed caller handles it.
    try:
        with sr.AudioFile(audio_path) as source:
            audio = r.record(source)
            try:
                text = r.recognize_google(audio)
                return text
            except sr.UnknownValueError:
                return ""
            except sr.RequestError as e:
                return f"Error: {e}"
    except Exception as e:
        # sr.AudioFile might fail if file not found or invalid format
        logger.error(f"Audio transcription failed: {e}")
        return f"Error: {e}"
