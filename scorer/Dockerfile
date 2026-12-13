FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY ml ./ml
# ml reuses the merchant categories of the generator
COPY generator ./generator
COPY scorer ./scorer

RUN useradd --system appuser
USER appuser

CMD ["python", "-m", "scorer.main"]
