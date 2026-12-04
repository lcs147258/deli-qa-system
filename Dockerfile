# DeliRAG Web 服务镜像（前端 + API 同容器：main.py 里 @app.get("/") 托管 static/index.html）
# 构建顺序有讲究：先装 CPU 版 torch，再装 requirements.txt ——
#   PyPI 的 Linux torch wheel 默认是 CUDA 版（连带 nvidia-* 约 3GB），
#   必须走 https://download.pytorch.org/whl/cpu；装完 CPU 版后
#   requirements.txt 里的 torch==2.10.0 已满足，pip 直接跳过，不会重装。
# requirements.txt 是 Windows 环境的 freeze 基线，pyreadline3 是 Windows 专用，容器内剔除。
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── 1. CPU 版 torch（独立成层：代码改动不会触发重新下载）──
RUN pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu

# ── 2. 其余依赖（requirements 改动才重建此层）──
COPY requirements.txt .
RUN grep -viE "^pyreadline3" requirements.txt > requirements.docker.txt \
    && pip install -r requirements.docker.txt

# ── 3. 应用代码（改动最频繁，放最后）──
COPY backend ./backend
COPY static ./static
COPY data ./data
COPY scripts ./scripts

# models/（BERT 分类器权重）与 .env.local 不打进镜像，运行时由 compose 挂载
EXPOSE 8082

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8082/',timeout=4)" || exit 1

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8082"]
