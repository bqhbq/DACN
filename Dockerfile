# Môi trường chạy CityFlow cho FedMARL-ATSC, build CityFlow TỪ MÃ NGUỒN TRONG ./cityflow
# của repo (bản đã can thiệp), không tải bản gốc từ GitHub.
# Build native trên linux/amd64 lẫn linux/arm64 (Apple Silicon).
#
# Build context là thư mục gốc repo (xem docker-compose.yml).

# Python 3.10: bản pybind11 đi kèm CityFlow không build được với Python >= 3.11.
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake git \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip wheel setuptools

# Các layer nặng, ít đổi, đặt TRƯỚC mã nguồn CityFlow để sửa C++ không phải cài lại.
# PyTorch bản CPU-only trước, để chặn việc tự tải bộ thư viện CUDA ~5GB.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

# CityFlow từ ./cityflow: chỉ phần cần để build (xem .dockerignore).
# Sửa C++ trong cityflow/src rồi `docker compose build`: chỉ build lại từ đây.
COPY cityflow/ /opt/CityFlow/
RUN pip install /opt/CityFlow \
 && rm -rf /opt/CityFlow \
 && python -c "import cityflow; print('CityFlow', cityflow.__version__)"

# Mã nguồn dự án không copy vào image; repo được mount vào /workspace lúc chạy.
WORKDIR /workspace

# Giữ container chạy ngầm để VS Code attach vào hoặc `docker compose exec`.
CMD ["sleep", "infinity"]
