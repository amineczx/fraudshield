FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY generator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY generator ./generator

RUN useradd --system appuser
USER appuser

CMD ["python", "-m", "generator.main"]
