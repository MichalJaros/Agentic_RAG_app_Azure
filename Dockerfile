FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=7860

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install \
    --no-cache-dir \
    --upgrade pip \
    && python -m pip install \
    --no-cache-dir \
    -r requirements.txt

RUN useradd \
    --create-home \
    --shell /bin/bash \
    appuser

COPY app.py .
COPY src/agentic_rag ./src/agentic_rag

RUN chown -R appuser:appuser /app /home/appuser

USER appuser

EXPOSE 7860

CMD ["python", "app.py"]
