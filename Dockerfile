# Free-tier Dockerfile — ONNX engine, cv2-free, Back4App Containers (256MB) me fit
FROM python:3.11-slim

WORKDIR /app

# libgl1/libglib2.0 opencv ke liye the — ab cv2 hat gaya, sirf minimal libs
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-free.txt .
RUN pip install --no-cache-dir -r requirements-free.txt

COPY . .

# Heatmap graphs build-time par banao: startup par onnx.load se RAM ~290MB tak jati thi
RUN python -c "import onnx_engine as e; [e._build_am_graph(m) for m in e.MODELS]"

# LRU memory cap: 256MB RAM me 1 model loaded rehta hai, doosra demand pe ~0.3s me load hota hai.
# 384px fracture model ko 2 loaded models ke sath ~25MB zyada peak RAM chahiye hoti hai.
# TTA_ENABLED=1: fracture model 3-view test-time augmentation (OOD false-positive fix)
ENV PRELOAD_MODELS=1 \
    MAX_LOADED_MODELS=1 \
    ORT_THREADS=1 \
    ORT_MEM_ARENA=0 \
    TTA_ENABLED=1 \
    INCONCLUSIVE_BELOW=60

# Secrets are NEVER baked into the image. Set these in the hosting dashboard
# (Back4App → App → Settings → Environment Variables):
#   DATABASE_URL, GROQ_API_KEY, JWT_SECRET (32+ chars),
#   ADMIN_USERNAME, ADMIN_PASSWORD (12+ chars), GMAIL_USER, GMAIL_APP_PASSWORD
# The app refuses to start without JWT_SECRET.

# Back4App/Render dynamic PORT dete hain; local pe 8000 default
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
