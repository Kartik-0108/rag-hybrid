FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/srv/data/models/hf \
    VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:${PATH}"
WORKDIR /srv
RUN useradd --create-home --uid 10001 rag && mkdir -p data/models data/processed data/chats \
    && chown -R rag:rag data
COPY pyproject.toml ./
RUN python -m venv /opt/venv && pip install --no-cache-dir uv \
    && uv pip install --no-cache -r pyproject.toml
COPY app ./app
USER rag
EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
