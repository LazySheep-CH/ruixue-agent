# 瑞雪地膜助手

[![CI](https://github.com/LazySheep-CH/ruixue-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/LazySheep-CH/ruixue-agent/actions/workflows/ci.yml)

瑞雪用中文回答农用地膜的用量、选型和田间问题。后端用 FastAPI 和 LangChain，网页用 Next.js。

第一次运行可以试试这个问题。

> 10 亩地铺 0.01 毫米厚的 PE 膜，要买多少公斤？

按项目里的[用量公式](backend/ruixue_agent/tools/calc.py)，估算值是 90 公斤。这个例子只需要模型服务和内置计算工具。

其他问题需要相应的数据。仓库没有附带原始文献、评测集、县级数据或训练好的预测模型。

| 想做的事 | 需要准备什么 |
| --- | --- |
| 查标准条文、核对论文出处 | 按[操作手册](docs/操作手册.md)导入文献，建立向量和关键词索引 |
| 询问自己的资料 | 登录后上传 PDF、TXT 或 Markdown，首次向量化需要下载嵌入模型 |
| 比较不同配方的降解率、透湿性和拉伸强度 | 准备[训练数据和模型](docs/预测模型工程化方案.md)，按地点预测还需要县级环境数据 |
| 分析田间实测值 | 上传 CSV，支持的列名见 [schema.py](backend/ruixue_agent/analysis/schema.py) |

## 本地运行

需要 Python 3.11 及以上、uv 和 Docker Compose。前端建议使用 Node.js 22。下面的命令从仓库根目录开始，已有配置文件可以跳过复制。

```bash
cp .env.example .env
cp docker/.env.example docker/.env
cp backend/config/config.example.yaml backend/config/config.yaml
```

在根目录的 `.env` 填入 `DEEPSEEK_API_KEY`。模型名称和服务地址在 `backend/config/config.yaml` 中配置。

```bash
(cd docker && docker compose up -d --wait)
cd backend
uv sync --locked
uv run alembic -c ruixue_agent/persistence/migrations/alembic.ini upgrade head
uv run uvicorn ruixue_app.main:app --env-file ../docker/.env --reload
```

打开 [API 文档](http://127.0.0.1:8000/docs) 检查服务。网页对话通过 Redis 传递事件，启动命令中的 `--env-file` 会在应用导入前加载 `REDIS_URL`。

另开终端，从仓库根目录启动前端。

```bash
cd frontend
npm ci
npm run dev
```

打开 [127.0.0.1:3000](http://127.0.0.1:3000) 注册账号。模型密钥只在后端使用。

## 开发

- [聊天路由](backend/ruixue_app/routes/chat.py)接收请求，[streaming.py](backend/ruixue_app/streaming.py)把工具进度和回答转成 SSE 事件。关闭网页后任务继续执行，刷新时凭 `run_id` 恢复。
- [builder.py](backend/ruixue_agent/agents/builder.py)装配模型和工具。新增内置工具时，在 [tools](backend/ruixue_agent/tools/__init__.py) 注册。
- 检索先在短文本块上找匹配，再取父块交给模型。PostgreSQL 保存原文，Milvus 保存向量索引。详见[架构说明](docs/架构说明.md)和[技术决策](DECISIONS.md)。

```bash
(cd backend && uv run ruff check . && uv run ruff format --check .)
(cd backend && SKIP_MODEL_TESTS=1 DEEPSEEK_API_KEY=sk-ci-dummy uv run pytest -q -rs)
(cd frontend && npm run check && npm run build)
```

测试使用占位密钥。缺少数据库、模型或评测集时，相关用例会列出跳过原因。运行集成测试请使用独立的测试库。

## 评测与部署

项目记录的 338 题检索评测中，纯向量检索的 Recall@1 为 0.593，加入 BM25 后为 0.631，重排后为 0.769。最终 Recall@10 为 0.979，MRR 为 0.849。这些数字衡量文献召回情况，回答本身另做[端到端评测](docs/Agent评测方法.md)。

[检索评测方法](docs/评测方法.md) · [本地模型对比](docs/自部署模型实测.md) · [数据来源](docs/数据来源.md) · [部署与备份](docs/运维手册.md) · [已知问题](https://github.com/LazySheep-CH/ruixue-agent/issues)

[MIT License](LICENSE)
