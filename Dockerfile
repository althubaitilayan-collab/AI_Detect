FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# CPU-only torch keeps the image much smaller
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Bake the wav2vec2 backbone into the image so startup needs no internet
RUN python -c "from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base'); Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')"

COPY backend/app backend/app
COPY member3_audio/robust_audio_classifier_head.pth member3_audio/robust_audio_classifier_head.pth
COPY models/visual/member2_final models/visual/member2_final

# Fail the build if the visual weights are a Git LFS pointer instead of the real file
RUN test "$(stat -c%s models/visual/member2_final/member2_efficientnet_b4_state_dict.pth)" -gt 1000000

WORKDIR /srv/backend
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
