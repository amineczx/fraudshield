FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY ml ./ml
# ml reuses the generator to build the training set
COPY generator ./generator

# Created before switching user so that the models volume is writable
RUN useradd --system appuser && mkdir data models && chown appuser data models
USER appuser

EXPOSE 8083
# Train on first start, when the models volume holds no usable model
CMD ["sh", "-c", "python -m ml.train --if-missing && exec uvicorn app.main:app --host 0.0.0.0 --port 8083"]
