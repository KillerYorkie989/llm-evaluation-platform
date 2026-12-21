# Mock-mode image. Live mode additionally needs LLM_EVAL_ENABLE_LIVE=true and provider keys.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data/datasets ./data/datasets

RUN useradd --create-home appuser && mkdir -p /app/data && chown appuser /app/data
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "llm_evaluation_platform.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
