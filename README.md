# InjectGuard

InjectGuard checks text, PDFs, images, and audio for suspicious instructions before they are passed to an AI system.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Set `OPENAI_API_KEY` in `.env` to enable OpenAI-based judging and image/audio transcription. Without it, text and PDF checks use local detectors, image checks use Tesseract when installed, and audio transcription is unavailable.

## Run with Docker

```sh
docker build -t injectguard .
docker volume create injectguard-data
docker run --rm -p 10000:10000 \
  --env-file .env \
  -e PORT=10000 \
  -e INJECTGUARD_AUDIT_LOG=/var/data/audit.jsonl \
  -v injectguard-data:/var/data \
  injectguard
```

Open `http://localhost:10000`. The container runs the app as a non-root user and installs Tesseract for local image OCR. Keep `.env` out of source control.

## Deploy to Render

1. Push this repository to GitHub.
2. In Render, create a **Blueprint** from the repository. Render will use [`render.yaml`](./render.yaml) to build the Docker image and configure the service.
3. Set `OPENAI_API_KEY` as a secret in Render if you want OpenAI-based judging and image/audio transcription. The site is public, so anyone can submit checks and use that key; apply an API spending limit.
4. The Blueprint provisions a persistent disk for the audit log. Audit records contain up to 200 characters of submitted content, so treat the disk and Render account as sensitive.

The service health check is `/api/health`. The Blueprint uses a paid Render plan because persistent disks are not available on the free web-service plan. If you remove the disk, audit history will be lost when the service restarts or redeploys.

## Configuration

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | Optional API key for OpenAI judging and image/audio transcription. |
| `OPENAI_MODEL` | OpenAI model name; defaults to `gpt-4o-mini`. |
| `INJECTGUARD_AUDIT_LOG` | Writable JSONL audit file path; defaults to `eval/reports/audit.jsonl`. |
| `PORT` | HTTP port; Render supplies this automatically. |