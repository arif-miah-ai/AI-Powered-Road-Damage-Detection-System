FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ROADVISION_DEVICE=cpu
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api ./api
COPY src ./src
COPY models ./models
COPY configs ./configs
COPY results/metrics.json results/validation_metrics.json ./results/
EXPOSE 10000
CMD ["sh","-c","exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
