FROM python:3.11-slim-bookworm AS builder

RUN pip install --no-cache-dir uv==0.5.11

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev

# 生产镜像使用 CPU 推理，移除训练环境的 CUDA 依赖。
RUN uv pip install --python /app/.venv/bin/python --reinstall \
        torch --index-url https://download.pytorch.org/whl/cpu \
 && rm -rf /app/.venv/lib/python3.11/site-packages/nvidia \
           /app/.venv/lib/python3.11/site-packages/triton \
    && find /app/.venv -name "__pycache__" -type d -prune -exec rm -rf {} +

ARG HF_ENDPOINT=https://huggingface.co
ENV HF_HOME=/opt/hf
RUN HF_ENDPOINT="$HF_ENDPOINT" /app/.venv/bin/python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-zh-v1.5')"

RUN for m in DR WVTR TS; do \
      test -f "models/predictors/$m/${m}_model.joblib" || \
      { echo "缺少预测模型产物 models/predictors/$m/。先训练:uv run python scripts/train/train.py $m"; exit 1; }; \
    done

RUN for f in county_soil.csv county_latlon.csv; do \
      test -f "data/predictors/$f" || \
      { echo "缺运行时数据 data/predictors/$f"; exit 1; }; \
    done

RUN test -f config/config.yaml || { echo "缺 config/config.yaml"; exit 1; }
RUN if grep -qE '(api_key|token|secret)[[:space:]]*:[[:space:]]*.?sk-' config/config.yaml; then \
      echo "config/config.yaml 里有明文密钥!改成 \$ENV_VAR 占位符再构建"; exit 1; \
    fi

FROM python:3.11-slim-bookworm AS runtime

WORKDIR /app

RUN useradd -m -u 1001 appuser

COPY --from=builder --chown=appuser:appuser /app /app
COPY --from=builder --chown=appuser:appuser /opt/hf /opt/hf

ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    PYTHONDONTWRITEBYTECODE=1
ENV HF_HUB_OFFLINE=1

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

ENV UVICORN_WORKERS=2
CMD ["sh", "-c", "exec uvicorn ruixue_app.main:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS}"]
