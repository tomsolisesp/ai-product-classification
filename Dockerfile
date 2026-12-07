FROM python:3.11-slim
WORKDIR /app
COPY requirements-photo.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-photo.txt && useradd -m app
COPY . .
RUN python -m product_classifier.photos && chown -R app:app /app/models
USER app
EXPOSE 8000
CMD ["uvicorn","product_classifier.api:app","--host","0.0.0.0","--port","8000"]
