"""Modality extractors package for InjectGuard."""

from injectguard.extractors.audio import extract_from_audio
from injectguard.extractors.image import extract_from_image
from injectguard.extractors.pdf import extract_from_pdf
from injectguard.extractors.router import (
    AUDIO_EXT,
    IMAGE_EXT,
    PDF_EXT,
    Modality,
    detect_modality,
    extract,
)
from injectguard.extractors.text import extract_from_text

__all__ = [
    "Modality",
    "PDF_EXT",
    "IMAGE_EXT",
    "AUDIO_EXT",
    "detect_modality",
    "extract",
    "extract_from_text",
    "extract_from_pdf",
    "extract_from_image",
    "extract_from_audio",
]
