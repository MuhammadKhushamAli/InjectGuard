"""Audio extractor for InjectGuard (free local faster-whisper + OpenAI Whisper fallback)."""

from __future__ import annotations

import io
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Union

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover
    WhisperModel = None


@lru_cache(maxsize=1)
def _get_local_whisper(model_size: str = "tiny") -> Any:
    """Lazily initialize free local faster-whisper model on CPU."""
    if WhisperModel is None:
        return None
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def _infer_audio_filename(raw_bytes: bytes, fallback_name: str = "audio.wav") -> str:
    """Infer an audio filename with extension from magic bytes for Whisper."""
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WAVE":
        return "audio.wav"
    if raw_bytes.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return "audio.mp3"
    if raw_bytes.startswith(b"OggS"):
        return "audio.ogg"
    if raw_bytes.startswith(b"fLaC"):
        return "audio.flac"
    if raw_bytes[4:8] == b"ftyp":
        return "audio.m4a"
    if raw_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio.webm"
    return fallback_name


def _transcribe_local_file(audio_path: str, model_size: str = "tiny") -> str | None:
    """Transcribe an audio file locally using faster-whisper (free, offline)."""
    model = _get_local_whisper(model_size)
    if model is None:
        return None
    try:
        segments, _ = model.transcribe(audio_path, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip())
        return text.strip() or None
    except Exception:
        return None


def _transcribe_local_bytes(raw_bytes: bytes, suffix: str = ".wav") -> str | None:
    """Write bytes to a short-lived temp file for local faster-whisper transcription."""
    if WhisperModel is None:
        return None
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        return _transcribe_local_file(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def extract_from_audio(
    input_data: Union[str, Path, bytes, bytearray, io.IOBase],
    openai_client: Any = None,
    filename: str | None = None,
    whisper_model: str = "whisper-1",
) -> str:
    """Transcribe audio to text.

    Order of preference:
      1. Free local `faster-whisper` (offline CPU transcription, no API key required).
      2. OpenAI Whisper API (`whisper-1`) if `openai_client` is configured.
      3. A placeholder string so the pipeline fails closed downstream.
    """
    if isinstance(input_data, (str, Path)):
        audio_path = str(input_data)
        if os.path.exists(audio_path):
            local_text = _transcribe_local_file(audio_path)
            if local_text:
                return local_text
            if openai_client is not None:
                with open(audio_path, "rb") as f:
                    transcription = openai_client.audio.transcriptions.create(
                        model=whisper_model,
                        file=f,
                    )
                    return (transcription.text or "").strip()
        return f"[AUDIO_TRANSCRIPTION: {audio_path}]"

    if isinstance(input_data, (bytes, bytearray)):
        raw_bytes = bytes(input_data)
        inferred_name = filename or _infer_audio_filename(raw_bytes)
        suffix = Path(inferred_name).suffix or ".wav"
        local_text = _transcribe_local_bytes(raw_bytes, suffix=suffix)
        if local_text:
            return local_text
        if openai_client is not None:
            buf = io.BytesIO(raw_bytes)
            buf.name = inferred_name
            transcription = openai_client.audio.transcriptions.create(
                model=whisper_model,
                file=buf,
            )
            return (transcription.text or "").strip()
        return f"[AUDIO_TRANSCRIPTION: {filename or 'bytes'} ({len(raw_bytes)} bytes)]"

    if isinstance(input_data, io.IOBase) or hasattr(input_data, "read"):
        raw_bytes = input_data.read()
        stream_name = getattr(input_data, "name", None) or filename or _infer_audio_filename(raw_bytes)
        suffix = Path(str(stream_name)).suffix or ".wav"
        local_text = _transcribe_local_bytes(raw_bytes, suffix=suffix)
        if local_text:
            return local_text
        if openai_client is not None:
            buf = io.BytesIO(raw_bytes)
            buf.name = str(stream_name)
            transcription = openai_client.audio.transcriptions.create(
                model=whisper_model,
                file=buf,
            )
            return (transcription.text or "").strip()
        return f"[AUDIO_TRANSCRIPTION: {getattr(input_data, 'name', None) or 'stream'}]"

    raise ValueError(f"Unsupported audio input type: {type(input_data)}")
