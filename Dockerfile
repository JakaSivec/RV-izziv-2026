FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 git ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    git wget curl

RUN pip install --upgrade pip

RUN pip install numpy opencv-python matplotlib scipy scikit-learn imageio[ffmpeg]

RUN pip install --no-cache-dir mediapipe==0.10.14

RUN pip install torch torchvision

RUN pip install git+https://github.com/facebookresearch/co-tracker.git
ENV TORCH_HOME=/root/.cache/torch
RUN mkdir -p /root/.cache/torch/hub/checkpoints

WORKDIR /workspace