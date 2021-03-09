FROM python:3.12.4-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEM_HOST=0.0.0.0 \
    MODEM_PORT=8088

WORKDIR /srv/modem

COPY pyproject.toml README.md ./
COPY modem ./modem
COPY server ./server
COPY cli ./cli

RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 10001 modem \
    && chown -R modem:modem /srv/modem
USER modem

EXPOSE 8088
HEALTHCHECK --interval=15s --timeout=4s --start-period=5s --retries=4 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/healthz', timeout=3)"

CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8088"]
