FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
RUN useradd -m api && chown -R api /srv
USER api
EXPOSE 8000
# 1 worker par conteneur : les métriques Prometheus restent cohérentes (scalez avec des réplicas)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
