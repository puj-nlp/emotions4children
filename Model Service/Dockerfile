FROM python:3.10-slim

# Instalamos dependencias del sistema necesarias para algunas librerías de imagen/math
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Instalamos las librerías evitando basura temporal
RUN pip install --no-cache-dir -r requirements.txt

# ¡IMPORTANTE! Asegúrate de tener el .dockerignore que mencionamos antes
COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]