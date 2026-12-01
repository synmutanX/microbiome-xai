# Streamlit demo app image (SPEC milestone M5).
# Slim base keeps the image small; it ships no curl/wget, so the healthcheck uses urllib.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Non-root user first, so WORKDIR and COPY --chown can put the app files under its home.
RUN useradd --create-home --shell /bin/sh app

WORKDIR /home/app

COPY --chown=app:app pyproject.toml README.md LICENSE ./
COPY --chown=app:app src/ src/
COPY --chown=app:app app/ app/
COPY --chown=app:app configs/ configs/
COPY --chown=app:app .streamlit/ .streamlit/

RUN pip install ".[app]"

USER app

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=5)"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless", "true"]
