import logging

import speech_recognition as sr

logger = logging.getLogger(__name__)
recognizer = sr.Recognizer()


def transcribe_local(audio_path: str) -> str:
    """Transcribe audio using the free Google Web Speech API"""
    try:
        with sr.AudioFile(audio_path) as source:
            audio = recognizer.record(source)

        try:
            return recognizer.recognize_google(audio)
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e:
            return f"Error: {e}"
    except Exception as e:
        logger.error(f"Audio transcription failed: {e}")
        return f"Error: {e}"
