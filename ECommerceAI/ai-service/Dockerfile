# Build from the repository root so ai-service, mcp-server, and ai-resources
# stay siblings. config.py treats that parent folder as the repo root.
#
#   docker build -f ai-service/Dockerfile .
#
# The root .dockerignore keeps both Windows .venv folders, .env, and data/ out.

FROM python:3.13-slim

WORKDIR /app

COPY ai-service/requirements.txt /tmp/ai-requirements.txt
RUN pip install --no-cache-dir -r /tmp/ai-requirements.txt

COPY ai-service/app /app/ai-service/app
COPY ai-service/scripts/__init__.py /app/ai-service/scripts/__init__.py
COPY ai-service/scripts/ingest_faq.py /app/ai-service/scripts/ingest_faq.py
COPY mcp-server /app/mcp-server
COPY ai-resources /app/ai-resources

WORKDIR /app/ai-service
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
