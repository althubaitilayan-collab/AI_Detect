FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# CPU-only PyTorch
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY backend/requirements.txt backend/requirements.txt
RUN grep -v -E '^(pytest|httpx)([<=>].*)?$' backend/requirements.txt > /tmp/requirements-runtime.txt \
    && pip install --no-cache-dir --prefer-binary -r /tmp/requirements-runtime.txt

# Cache the Wav2Vec2 backbone
RUN python -c "from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base'); Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')"

# Backend application
COPY backend/app backend/app

# Visual V2 model
COPY models/visual/member2_v2_facecrop/efficientnet_weights_v2.pth models/visual/member2_v2_facecrop/efficientnet_weights_v2.pth

# Video frame pipeline and YuNet asset
COPY data_pipeline/ data_pipeline/

# Audio V4 ensemble weights
COPY member3_audio/v4_robust/models/ member3_audio/v4_robust/models/

# Verify model weights are real files, not missing or empty
RUN test "$(stat -c%s models/visual/member2_v2_facecrop/efficientnet_weights_v2.pth)" -gt 1000000 \
    && test "$(find member3_audio/v4_robust/models -name 'robust_audio_classifier_head_v4_seed*.pth' | wc -l)" -eq 3

ENV AI_AUDIO_VERSION=v4
ENV PYTHONPATH=/srv

WORKDIR /srv/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
