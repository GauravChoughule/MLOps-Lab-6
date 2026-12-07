# ml-metadata only publishes Linux and macOS wheels, so the lab runs in a
# Linux container. This keeps the setup identical on Windows, macOS and Linux.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# g++ is needed to build pyfarmhash, a TFDV dependency without a prebuilt wheel.
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Hide library deprecation noise so the lab output stays readable.
ENV PYTHONWARNINGS=ignore::FutureWarning,ignore::DeprecationWarning     GLOG_minloglevel=2

COPY data ./data
COPY src ./src
COPY tests ./tests
COPY pytest.ini .

# Metadata store and step outputs live here; mount it to keep them on the host.
VOLUME ["/app/workspace"]

CMD ["python", "-m", "src.demo"]
