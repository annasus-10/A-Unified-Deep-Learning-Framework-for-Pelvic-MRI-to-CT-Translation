FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV SPACES_KEY=${SPACES_KEY}
ENV SPACES_SECRET=${SPACES_SECRET}
ENV SPACES_BUCKET=cp-models
ENV SPACES_REGION=sgp1

RUN python utils/download_models.py

EXPOSE 80

CMD ["python", "app.py"]
