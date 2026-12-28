# API image. Data and model are mounted, never baked in:
#   docker build -t datp-api .
#   docker run --rm -p 127.0.0.1:8000:8000 \
#     -v "$PWD/data/processed:/srv/data/processed:ro" -v "$PWD/artifacts/model:/srv/artifacts/model:ro" datp-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# Online serving needs neither transformers nor torchvision, so only its own dependencies go in.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
 && pip install "numpy>=1.26" "pandas>=2.1" "pyarrow>=15" "fastapi>=0.110" "uvicorn>=0.29"

COPY pyproject.toml /build/
COPY src /build/src
RUN pip install --no-deps /build && rm -rf /build \
 && useradd --system --uid 10001 --no-create-home datp

USER datp
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# 0.0.0.0 is needed inside the container; publish the port on 127.0.0.1 as shown above.
CMD ["python", "-m", "datp.serving.api", "--root", "/srv", "--host", "0.0.0.0", "--port", "8000"]
