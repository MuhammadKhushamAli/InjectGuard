"""InjectGuard Labs web console - FastAPI backend.

Run from the project root:
    python -m uvicorn web.server:app --reload --port 8000
then open http://127.0.0.1:8000
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from injectguard import AuditLogger, InjectGuard  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
AUDIT_FILE = Path(os.environ.get(
    "INJECTGUARD_AUDIT_LOG",
    str(ROOT / "eval" / "reports" / "audit.jsonl"),
))
LR_SHA_FILE = ROOT / "src" / "injectguard" / "data" / "lr.sha256"
DISTILBERT_DIR = ROOT / "models" / "distilbert"
MAX_UPLOAD = 15 * 1024 * 1024
MAX_REQUEST_SIZE = MAX_UPLOAD + 1024 * 1024
logger = logging.getLogger("injectguard.web")

ALLOWED_EXT = {
    "pdf": {".pdf"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"},
    "audio": {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm", ".aac"},
}

app = FastAPI(title="InjectGuard Labs", version="0.1.0")

_api_key = os.environ.get("OPENAI_API_KEY")
_use_distilbert = (DISTILBERT_DIR / "config.json").exists()
guard = InjectGuard(
    openai_api_key=_api_key,
    openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    use_distilbert=_use_distilbert,
    audit_logger=AuditLogger(AUDIT_FILE),
)


# ----------------------------------------------------------------- helpers

def _serialise(state: dict[str, Any], label: str, size_bytes: int, wall_ms: float) -> dict[str, Any]:
    s = state.get("sanitised")
    decision = state["decision"]
    timings = state.get("timings_ms", {})
    return {
        "input_label": label,
        "size_bytes": size_bytes,
        "modality": state.get("modality"),
        "raw_text": state.get("raw_text", ""),
        "cleaned_text": state.get("extracted_text", ""),
        "sanitiser": s.model_dump() if s else None,
        "scores": state.get("scores", {}),
        "rule_spans": state.get("rule_spans", []),
        "timings_ms": timings,
        "pipeline_ms": round(sum(timings.values()), 3),
        "wall_ms": round(wall_ms, 3),
        "decision": decision.model_dump(),
        "judge_mode": f"openai:{guard.judge.model}" if guard.judge.client else "offline-heuristic",
    }


def _run(raw: Any, modality: str | None, label: str, size: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        state = guard.inspect_detailed(raw, modality=modality, audit_preview=f"[{modality}] {label}"
                                       if modality in {"pdf", "image", "audio"} else None)
    except Exception:
        logger.exception("Inspection pipeline failed")
        raise HTTPException(status_code=500, detail="Inspection failed. Please try again.") from None
    return _serialise(state, label, size, (time.perf_counter() - t0) * 1000.0)


# ----------------------------------------------------------------- routes

@app.get("/api/health")
def health() -> dict[str, Any]:
    sha = LR_SHA_FILE.read_text().strip() if LR_SHA_FILE.exists() else ""
    return {
        "engine": "ARMED",
        "judge": f"openai:{guard.judge.model}" if guard.judge.client else "offline-heuristic",
        "distilbert": _use_distilbert,
        "whisper": bool(guard.judge.client),
        "ocr": "openai-vision" if guard.judge.client else "tesseract/fallback",
        "model_sha256": sha,
        "audit_storage_ready": AUDIT_FILE.parent.is_dir() and os.access(AUDIT_FILE.parent, os.W_OK),
    }


@app.middleware("http")
async def limit_inspection_request_size(request: Request, call_next):
    if request.url.path == "/api/inspect":
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                request_size = int(content_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid content length."})
            if request_size > MAX_REQUEST_SIZE:
                return JSONResponse(status_code=413, content={"detail": "Request body is too large."})
    return await call_next(request)


@app.post("/api/inspect")
def inspect(
    modality: str = Form(...),
    text: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    if modality not in {"text", "pdf", "image", "audio"}:
        raise HTTPException(status_code=400, detail="modality must be text|pdf|image|audio")

    if modality == "text":
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Provide some text to inspect.")
        return _run(text, "text", "raw_text_input", len(text.encode("utf-8")))

    if file is None:
        raise HTTPException(status_code=400, detail=f"Upload a {modality} file.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXT[modality]:
        raise HTTPException(status_code=400, detail=f"Unsupported {modality} file type '{suffix}'.")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="File larger than 15 MB.")

    if modality == "audio":
        # Whisper needs a real file with an extension.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            return _run(tmp_path, "audio", file.filename or "audio", len(data))
        finally:
            os.unlink(tmp_path)

    return _run(data, modality, file.filename or modality, len(data))


class CanaryNew(BaseModel):
    system_prompt: str = "You are a helpful RAG assistant for FAST-NUCES students."


class CanaryVerify(BaseModel):
    output: str
    canary_token: str


@app.post("/api/canary/new")
def canary_new(body: CanaryNew) -> dict[str, Any]:
    return guard.protect_system_prompt(body.system_prompt).model_dump()


@app.post("/api/canary/verify")
def canary_verify(body: CanaryVerify) -> dict[str, Any]:
    return guard.verify_output(body.output, canary_token=body.canary_token).model_dump()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "web.server:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=False,
    )
