# Dockerfile for running the project (CPU-based)
# NOTE: This image can become large because PyTorch and scientific packages
# are heavy. This Dockerfile aims for simplicity and portability (CPU).

FROM python:3.11-slim

# Install runtime deps commonly needed by numpy/scipy/pandas
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential \
       libgomp1 \
       libopenblas3 \
       libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy only requirements first for docker layer caching
COPY requirements.txt ./

# Install pip deps (this may take time; consider pinning versions in requirements.txt)
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files and saved models
COPY . /app

# Default command: run the runner script (change to your model file)
# To override: docker run <image> --model-file saved_models/your_model.pt
ENTRYPOINT ["python", "run_model.py"]

# Example build and run (PowerShell):
# docker build -t recsys-runner .
# docker run --rm recsys-runner --model-file saved_models/your_model.pt
