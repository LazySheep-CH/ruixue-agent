# 瑞雪（ruixue-agent）

瑞雪是面向农用地膜研发与选型的决策支持系统。试验前，按当地土壤和气候条件筛选生物降解地膜配方。试验后，用田间记录核对模型的预测，查阅相关论文和标准。

> 新疆尉犁县的棉田，计划覆膜 150 天，膜厚 10 μm。PBAT 和 PLA 按 70∶30 还是 80∶20 配，哪组更值得先做小区试验？

筛选时要兼顾保墒、铺膜强度和后期降解。即使两组膜在第 150 天的降解率相同，也可能一组早早就破了，另一组撑过了整个保墒期。模型能帮忙缩小试验范围，实际破膜时间还得靠田间观察。

## 配方怎么比

语言模型从问题中提取地点、覆膜天数和厚度，调用 [`screen_film_recipes`](backend/ruixue_agent/tools/optimize.py)。一次调用就能算完七组配方。PBAT 占比从 0% 到 100%，中间取 40%、60%、70%、80% 和 90%，其余为 PLA。

七组配方共用一份[环境数据](backend/ruixue_agent/predictors/environment.py)。土壤参数查 SoilGrids 县级表，气象参数取 NASA POWER 日数据。上例默认以去年的今天为截止日期，往前取 150 天，算平均气温和累计降水。这个窗口可能和实际棉季错开，复盘具体试验时建议用当季实测值。

三个回归模型分别计算下列指标，语言模型根据结果解释取舍。

| 预测指标 | 模型 | 五折交叉验证 R² | 只用实测标签时的 R² |
| --- | --- | ---: | ---: |
| 降解率 DR（%） | XGBoost | 0.9496 | 0.9496 |
| 水蒸气透过率 WVTR（g/(m²·d)） | ExtraTrees | 0.8493 | 约 0.80 |
| 拉伸强度 TS（MPa） | ExtraTrees | 0.8671 | 约 0.73 |

[训练记录](docs/预测模型工程化方案.md)中的降解率数据没有缺失。后两项有一部分目标值由 TabPFN 补齐，算进交叉验证时得分偏高。最后一列取自[训练脚本](backend/scripts/train/train.py)中单独记录的实测标签结果。这些分数来自训练集内部的比较，换到尉犁县还需要当地数据验证。

**试算时固定膜厚**，因为降解率训练集中厚度在 8–20 μm 的样本[只有 18 条](backend/ruixue_agent/predictors/schema.py)。固定其他条件，把厚度从 8 μm 改到 15 μm，模型的输出几乎不变。因此[试算代码](backend/ruixue_agent/predictors/optimize.py)只比较配比，不据此推荐膜厚。

## 用田间记录核对预测

下面是两组配方的 CSV 示例，数字只用于演示格式。

```csv
PBAT含量(%),PLA含量(%),膜厚(μm),覆膜天数,平均温度(℃),累计降水(mm),降解率(%)
70,30,10,150,22,85,32
80,20,10,150,22,85,41
```

上传后可以问「模型在这批地块上是不是普遍低估了降解率？」[分析模块](backend/ruixue_agent/analysis/analyze.py)会留出降解率这一列，用其余条件逐行预测，再计算平均绝对误差（MAE）和平均偏差。偏差按实测值减预测值计算，正值表示模型低估。结果还会列出偏差最大的几条记录（最多五条），便于回查原表。

三项性能至少填一项实测值。缺少的输入特征按训练集的中位数补齐。可识别的中文列名见 [schema.py](backend/ruixue_agent/analysis/schema.py)。

## 文献检索

查论文时，试验条件和结果经常写在不同段落里。[检索器](backend/ruixue_agent/rag/retriever.py)先用 Milvus 搜短文本块，合并属于同一父块的结果，再与 PostgreSQL 中的 BM25 结果做 RRF 融合。重排时读父块全文，保留文献标题、年份和页码供核对。

项目用 1,578 篇文献和标准建库。[338 题评测集](docs/评测方法.md)中有 48 道题专门测试资料不足时能否拒答，检索指标按其余 290 道题计算。纯向量检索的 Recall@1 是 0.593，加入 BM25 后为 0.631，重排后为 0.769。最终 Recall@10 为 0.979，MRR 为 0.849。

[检索实验记录](docs/检索优化记录.md)里有一组反例。把口语问题改写成专业术语后，单标注评测的 Recall@3 提高了。允许同一问题有多个正确出处后，用原问题检索的 Recall@3 是 0.910，改写后是 0.897。考虑到改写还要额外调用一次语言模型，目前默认关闭。

## 对话与任务恢复

网页向 FastAPI 的 `/chat/stream` 提交问题，第一帧返回 `run_id`。[后台线程池](backend/ruixue_app/runs.py)执行任务，Redis Stream 暂存工具进度和回答片段，PostgreSQL 保存最终结果。刷新页面时，[前端](frontend/src/core/store.ts)凭 `run_id` 查状态。任务还在跑就重放事件，已结束就直接读结果，避免重复调用模型。

## 本地运行

仓库不含原始文献、评测集、县级数据和预测模型权重。启动服务后可以先试用量估算或上传自己的 PDF。运行配方试算还需要在 `backend/data/predictors/` 准备县级数据，并在 `backend/models/predictors/` 放好 DR、WVTR 和 TS 的模型文件及模型卡。

<details>
<summary>启动后端和网页</summary>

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

[文献入库](docs/操作手册.md) · [服务架构](docs/架构说明.md) · [本地模型与 API 对比](docs/自部署模型实测.md) · [部署与备份](docs/运维手册.md) · [MIT](LICENSE)
