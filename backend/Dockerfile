FROM python:3.11-slim

WORKDIR /app/backend
ENV ALLOW_DEMO_OTP=0

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ .
COPY data/ /app/data/
RUN python train_model.py

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
