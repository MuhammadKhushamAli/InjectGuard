"""Modality detection and extractor routing for InjectGuard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from injectguard.extractors.audio import extract_from_audio
from injectguard.extractors.image import extract_from_image
from injectguard.extractors.pdf import extract_from_pdf
from injectguard.extractors.text import extract_from_text

Modality = Literal["text", "audio", "image", "pdf"]

PDF_EXT = (".pdf",)
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff")
AUDIO_EXT = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".webm")


def detect_modality(
    raw_input: Any,
    explicit_modality: Modality | None = None,
) -> Modality:
    """Detect input modality from explicit override, object type, magic bytes, or file extension."""
    if explicit_modality is not None:
        return explicit_modality

    if hasattr(raw_input, "format") and hasattr(raw_input, "size"):
        return "image"

    if isinstance(raw_input, (bytes, bytearray)):
        raw = bytes(raw_input)
        if raw.startswith(b"%PDF"):
            return "pdf"
        if raw.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF")) and (
            raw.startswith(b"\x89PNG") or raw.startswith(b"\xff\xd8\xff") or raw.startswith(b"GIF8") or raw[8:12] == b"WEBP"
        ):
            return "image"
        if raw.startswith((b"RIFF", b"ID3", b"OggS", b"fLaC", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\x1a\x45\xdf\xa3")) or raw[4:8] == b"ftyp":
            return "audio"
        return "text"

    if isinstance(raw_input, (str, Path)):
        lower = str(raw_input).strip().lower()
        if lower.endswith(PDF_EXT):
            return "pdf"
        if lower.endswith(IMAGE_EXT):
            return "image"
        if lower.endswith(AUDIO_EXT):
            return "audio"

    return "text"


def extract(
    raw_input: Any,
    modality: Modality | None = None,
    openai_client: Any = None,
) -> str:
    """Route raw_input to the appropriate modality extractor and return extracted text."""
    resolved = detect_modality(raw_input, explicit_modality=modality)

    if resolved == "pdf":
        return extract_from_pdf(raw_input, openai_client=openai_client)
    if resolved == "image":
        return extract_from_image(raw_input, openai_client=openai_client)
    if resolved == "audio":
        return extract_from_audio(raw_input, openai_client=openai_client)
    return extract_from_text(raw_input)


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
