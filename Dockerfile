FROM python:3.11-slim

WORKDIR /app

# Dependencias mínimas del sistema para OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Instalar PyTorch solo CPU primero para no descargar GB de CUDA innecesarios
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Instalar resto de dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código, frontend y los pesos del modelo
COPY app.py .
COPY static ./static
COPY runs/detect/daily_blitz-6/weights/best.pt ./best.pt

ENV MODEL_PATH=/app/best.pt
ENV DEVICE_MODE=cpu

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]