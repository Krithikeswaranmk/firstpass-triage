FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 app
WORKDIR /app
COPY --chown=app . .
RUN pip install --no-cache-dir -e ".[server,ocr]" && chown -R app /app
USER app
RUN python -c "from firstpass.embed import _model_dir; _model_dir()"
EXPOSE 7860
CMD ["uvicorn", "firstpass.server:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
