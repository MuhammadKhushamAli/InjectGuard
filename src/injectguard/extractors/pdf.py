"""PDF extractor for InjectGuard (text runs, metadata, and embedded image OCR)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Union

from injectguard.extractors.image import extract_from_image

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

_PDF_METADATA_KEYS = ("/Title", "/Subject", "/Author", "/Keywords", "/Creator")


def extract_from_pdf(
    input_data: Union[str, Path, bytes, bytearray, io.IOBase],
    extract_images: bool = True,
    openai_client: Any = None,
) -> str:
    """Extract every text run, metadata field, and embedded image text from a PDF.

    PDF text extraction ignores colour, font size, and clipping, so white-on-white or
    1pt "invisible" instructions planted by an attacker become visible to later layers.
    Embedded images are also OCR'd (like LangChain's `extract_images=True`) so attackers
    cannot hide injections inside screenshots embedded in a PDF.
    """
    if PdfReader is None:
        raise RuntimeError("pypdf is required for PDF extraction: pip install pypdf")

    if isinstance(input_data, (bytes, bytearray)):
        stream: Any = io.BytesIO(bytes(input_data))
    elif isinstance(input_data, io.IOBase):
        stream = input_data
    else:
        stream = str(input_data)

    reader = PdfReader(stream)

    sections: list[str] = []
    metadata = getattr(reader, "metadata", None)
    if metadata:
        meta_lines: list[str] = []
        for key in _PDF_METADATA_KEYS:
            value = metadata.get(key)
            if value:
                cleaned = str(value).strip()
                if cleaned:
                    meta_lines.append(f"{key.lstrip('/')}: {cleaned}")
        if meta_lines:
            sections.append("\n".join(meta_lines))

    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            sections.append(page_text)

        if extract_images:
            try:
                images = getattr(page, "images", []) or []
                for img_file in images:
                    img_bytes = getattr(img_file, "data", None)
                    if not img_bytes:
                        continue
                    ocr_text = extract_from_image(img_bytes, openai_client=openai_client)
                    if ocr_text and not ocr_text.startswith("[IMAGE_OCR_FALLBACK:"):
                        sections.append(ocr_text)
            except Exception:
                continue

    return "\n".join(sections).strip()
