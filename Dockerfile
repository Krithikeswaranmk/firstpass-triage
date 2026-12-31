FROM python:3.12-slim
RUN useradd -m -u 1000 app
WORKDIR /app
COPY --chown=app . .
RUN pip install --no-cache-dir -e ".[server]" && chown -R app /app
USER app
RUN python -c "from firstpass.embed import _model_dir; _model_dir()"
# Fits a 512 MB host. The full install, with OCR, is `pip install -e ".[server,ocr]"`.
ENV FIRSTPASS_SMALL=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "exec uvicorn firstpass.server:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
