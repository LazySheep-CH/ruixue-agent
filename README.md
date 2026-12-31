# 瑞雪（ruixue-agent）

瑞雪是一套生物降解地膜选型工具，用来初筛 PBAT/PLA 配方、核对田间试验结果和查阅文献。

给定地点、覆膜天数和膜厚，[回归模型](backend/ruixue_agent/predictors/optimize.py)结合当地土壤和气象数据，估算不同配方的降解率、水蒸气透过率和拉伸强度。有了田间实测数据，可以上传 CSV，[逐行对比预测值和实测值](backend/ruixue_agent/analysis/analyze.py)。

语言模型负责调用工具和解释结果。查论文和标准时，[检索器](backend/ruixue_agent/rag/retriever.py)结合向量检索与 BM25，按段落重排，附上原文出处。

仓库不含原始文献、评测集、县级环境数据和预测模型权重。

<details>
<summary>本地运行</summary>

需要 Python 3.11+、uv、Docker Compose 和 Node.js。当前锁文件使用 CUDA 12.6 版 PyTorch，macOS 无法直接安装。

从仓库根目录执行，已有配置文件可跳过复制。

```sh
cp .env.example .env
cp docker/.env.example docker/.env
cp backend/config/config.example.yaml backend/config/config.yaml
```

在根目录的 `.env` 填入 `DEEPSEEK_API_KEY`，然后启动后端。

```sh
(cd docker && docker compose up -d --wait)
cd backend
uv sync --locked
uv run alembic -c ruixue_agent/persistence/migrations/alembic.ini upgrade head
uv run uvicorn ruixue_app.main:app --env-file ../docker/.env --reload
```

另开终端，从仓库根目录启动前端。

```sh
cd frontend
npm ci
npm run dev
```

打开 [localhost:3000](http://localhost:3000) 注册账号。后端接口见 [localhost:8000/docs](http://localhost:8000/docs)。

</details>

<details>
<summary>检索评测</summary>

[338 题评测](docs/评测方法.md)中，检索指标按 290 道可回答的问题计算。纯向量检索的 Recall@1 为 0.593，加入 BM25 后为 0.631，重排后为 0.769。最终 Recall@10 为 0.979，MRR 为 0.849。

</details>

[架构说明](docs/架构说明.md) · [文献入库](docs/操作手册.md) · [预测模型](docs/预测模型工程化方案.md) · [MIT](LICENSE)
