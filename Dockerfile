FROM python:3.14-slim
LABEL author="Houyem Bensaid"
WORKDIR /app
ADD requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt
ADD app.py model.joblib scaler.joblib ./
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
