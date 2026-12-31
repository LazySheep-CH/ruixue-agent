#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/../.."
COMPOSE="docker compose -f docker/docker-compose.yml -f docker/docker-compose.prod.yml"

say() { printf '\n\033[1;36m▶ %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

say "前置检查"
[ -f docker/.env ]      || die "缺 docker/.env(基础设施配置)"
[ -f docker/.env.prod ] || die "缺 docker/.env.prod,先 cp docker/.env.prod.example docker/.env.prod 并填真值"

grep -Eq '^RUIXUE_JWT_SECRET=[^[:space:]]+' docker/.env.prod || \
  die "请在 docker/.env.prod 设置 RUIXUE_JWT_SECRET（旧模板中的 JWT_SECRET 需更名）"
grep -q '^DEEPSEEK_API_KEY=sk-' docker/.env.prod || die "docker/.env.prod 里 DEEPSEEK_API_KEY 没填"

for k in HTTP_PORT HTTPS_PORT APP_TAG UVICORN_WORKERS; do
  grep -q "^$k=" docker/.env.prod 2>/dev/null && die "请把 $k 移到 docker/.env，供 Compose 插值。"
done

for m in DR WVTR TS; do
  [ -f "backend/models/predictors/$m/${m}_model.joblib" ] || \
    die "缺预测模型 models/predictors/$m/,先训练:cd backend && uv run python scripts/train/train.py $m"
done
echo "  ✓ 配置与模型产物齐备"

say "构建镜像(首次会下载嵌入模型,约几分钟)"
$COMPOSE build

say "启动基础设施(PostgreSQL / Redis / Milvus)"
$COMPOSE up -d --wait postgres redis milvus
echo "  ✓ 依赖已就绪"

say "执行数据库迁移"
$COMPOSE run --rm migrate || die "数据库迁移失败，已中止部署"

say "启动应用(app / web / nginx)"
$COMPOSE up -d --wait app web nginx

say "冒烟验证"
PORT="$(grep -E '^HTTP_PORT=' docker/.env 2>/dev/null | cut -d= -f2)"
for i in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:${PORT:-80}/api/health/ready" >/dev/null 2>&1; then
    echo "  ✓ /api/health/ready 通过"
    curl -fsS "http://127.0.0.1:${PORT:-80}/" >/dev/null && echo "  ✓ 前端页面可访问"
    say "部署完成 → http://127.0.0.1:${PORT:-80}"
    exit 0
  fi
  sleep 2
done

$COMPOSE logs --tail=50 app nginx
die "健康检查 60 秒内未通过,日志见上。回滚:APP_TAG=<上一个版本> bash scripts/ops/deploy.sh"
