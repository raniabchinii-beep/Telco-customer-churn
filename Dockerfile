FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# Dépendances d'abord : cette couche est mise en cache tant que requirements-api.txt ne change pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/api.py src/prepare.py ./src/
COPY deploy/ ./deploy/

RUN useradd -m appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "--app-dir", "src", "api:app", "--host", "0.0.0.0", "--port", "8000"]
