FROM python:3.10-slim

WORKDIR /app

# Install system dependencies required for OpenCV, audio processing, etc.
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
# (Assuming the volume mount overrides this in dev, but good for prod)
COPY . .

# Ensure python path is set correctly
ENV PYTHONPATH=/app

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
