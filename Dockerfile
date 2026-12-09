FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY train.py .

ENV MLFLOW_TRACKING_URI=file:/app/mlruns

CMD ["python", "train.py"]