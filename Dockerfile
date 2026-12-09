FROM python:3.12.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models

# LightGBM needs libgomp1 to run, so we need to install it in the image because the slim version of Python does not include it by default.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) firstly only requirements: they change rarely, so we can cache them in a separate layer
COPY requirements.txt .
RUN pip install -r requirements.txt


# 2) Model: specific files, which are not part of the package, but are needed for inference. They change rarely, so we can cache them in a separate layer.
COPY models/model.joblib models/metadata.json models/


# 3) then the rest of the code: it changes more often, so it goes after the requirements and model layers, so we don't have to rebuild the previous layers if only the code changes.
COPY pyproject.toml ./
COPY src/ src/
RUN pip install --no-deps .


RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]