# 瑞雪（ruixue-agent）

瑞雪用来查农用地膜的论文和标准，回答里会标出文献出处。有田间试验数据的话，可以上传 CSV，看看降解率、拉伸强度的实测值和模型预测差多少。

> 吐丝期过后，铺普通黑膜的地块，膜下温度高几度？

这是[评测集](docs/评测方法.md)里的一道题。那次检索除了找到写明温差的原文，还找到了近十段同样在讲地温的文字。重排模型给这几段打了 0.92 到 0.98 分，却没有一段能回答“高几度”。

后来就没再拿重排分数自动标答案。换标注方法、试查询改写的过程都记在[检索实验记录](docs/检索优化记录.md)里。

---

仓库不含原始文献、评测集、县级环境数据和预测模型权重。启动后可以在网页上传自己的 PDF，批量导入见[操作手册](docs/操作手册.md)。

<details>
<summary>本地运行</summary>

需要 Python 3.11+、uv、Docker Compose 和 Node.js。当前分支锁定了 CUDA 12.6 版 PyTorch，适用于 Linux 和 Windows。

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
<summary>检索结果（338 题）</summary>

其中 48 道题在库里没有答案，用于测试拒答。其余 290 道题用于计算检索指标。

| 检索方式 | Recall@1 |
| --- | ---: |
| 向量检索 | 0.593 |
| 向量检索 + BM25 | 0.631 |
| 向量检索 + BM25 + 重排 | 0.769 |

重排后的 Recall@10 为 0.979，MRR 为 0.849。实现见 [retriever.py](backend/ruixue_agent/rag/retriever.py)。

</details>

[预测模型](docs/预测模型工程化方案.md) · [架构说明](docs/架构说明.md) · [部署](docs/运维手册.md) · [MIT](LICENSE)
