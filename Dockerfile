FROM python:3.14-slim
WORKDIR /srv

# OpenCV, which Ultralytics imports, needs these system libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The CPU build of PyTorch is far smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY app ./app
COPY models ./models

RUN useradd --create-home appuser
USER appuser
ENV YOLO_CONFIG_DIR=/tmp PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
