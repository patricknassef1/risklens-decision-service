# python:3.10-slim matches the interpreter this project was trained and tested with
FROM python:3.10-slim

WORKDIR /app

# dependencies first, so the layer is cached while the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# only what the service needs at runtime
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/
COPY config.toml .

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
