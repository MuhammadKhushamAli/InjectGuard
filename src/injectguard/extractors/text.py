"""Text extractor for InjectGuard."""

from __future__ import annotations

from pathlib import Path
from typing import Union


def extract_from_text(input_data: Union[str, bytes, bytearray, Path]) -> str:
    """Normalize text from a string, UTF-8 bytes, or a plain-text file path.

    Preserves internal obfuscation characters (such as zero-width spaces or homoglyphs)
    so downstream Layer 1 Sanitiser can detect and unmask them.
    """
    if isinstance(input_data, Path):
        if input_data.exists() and input_data.is_file():
            text = input_data.read_text(encoding="utf-8", errors="replace")
        else:
            text = str(input_data)
    elif isinstance(input_data, (bytes, bytearray)):
        text = bytes(input_data).decode("utf-8", errors="replace")
    else:
        text = str(input_data)

    return text.replace("\r\n", "\n").replace("\r", "\n").strip()
