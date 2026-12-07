FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m app
COPY . .
USER app
EXPOSE 8000
CMD ["uvicorn","product_classifier.api:app","--host","0.0.0.0","--port","8000"]
