import logging
from threading import Lock
from typing import Dict

logger = logging.getLogger(__name__)

_MODEL_CACHE: Dict[str, object] = {}
_MODEL_LOCK = Lock()


def get_sentence_transformer(model_name: str, *, local_files_only: bool = False):
    """Return a process-wide cached SentenceTransformer instance."""
    normalized_model_name = (model_name or "").strip()
    if not normalized_model_name:
        raise ValueError("model_name is required")

    cached_model = _MODEL_CACHE.get(normalized_model_name)
    if cached_model is not None:
        return cached_model

    with _MODEL_LOCK:
        cached_model = _MODEL_CACHE.get(normalized_model_name)
        if cached_model is not None:
            return cached_model

        from sentence_transformers import SentenceTransformer

        logger.info("Loading SentenceTransformer model: %s", normalized_model_name)
        model = SentenceTransformer(
            normalized_model_name,
            local_files_only=local_files_only,
        )
        _MODEL_CACHE[normalized_model_name] = model
        logger.info("Loaded SentenceTransformer model: %s", normalized_model_name)
        return model
