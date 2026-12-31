"""按类别分批解析 PDF，重跑时跳过已有解析结果的文档。"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

PROJ = Path(__file__).resolve().parent.parent
OUT_ROOT = Path(os.getenv("MINERU_OUT", PROJ / "mineru-out"))
TMP_ROOT = PROJ / "data" / "raw"
BATCH = 40


def load_id_map() -> dict[str, str]:
    """从 raw_manifest 读 {sanitized_filename: document_id}。"""
    mf = PROJ / "data" / "raw" / "raw_manifest.jsonl"
    rows = [json.loads(line) for line in mf.read_text(encoding="utf-8").splitlines()]
    return {r["sanitized_filename"]: r["document_id"] for r in rows if not r.get("excluded")}


def is_done(out_dir: Path, did: str) -> bool:
    """已完成 = 该文档目录下任意子目录里有 content_list.json。

    注意:MinerU 的输出子目录名 = 它实际用的方法(auto/ 或 txt/ 或 ocr/)。
    不能写死 'auto':-m txt 模式的输出目录名不同,会被误判为未解析。
    """
    return any((out_dir / did).glob("*/*_content_list.json"))


def fmt(sec: float) -> str:
    h, m = int(sec // 3600), int(sec % 3600 // 60)
    return f"{h}小时{m}分" if h else f"{m}分{int(sec % 60)}秒"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--method",
        default="auto",
        choices=["auto", "txt", "ocr"],
        help="auto=让MinerU自己判断(默认);txt=强制文本模式(auto挂死时用它救)",
    )
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--mineru", default="mineru", help="MinerU 可执行文件路径")
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch 必须为正整数")

    env = os.environ.copy()
    env.setdefault("MINERU_MODEL_SOURCE", "huggingface")
    env["PYTHONUTF8"] = "1"

    id_map = load_id_map()

    batches = []
    total = 0
    for cat in ("literature", "standards"):
        out = OUT_ROOT / cat
        out.mkdir(parents=True, exist_ok=True)
        pdfs = sorted((PROJ / "data" / "raw" / cat).glob("*.pdf"))
        pending = []
        for p in pdfs:
            did = id_map.get(p.name)
            if not did:
                print(f"  注意:manifest 里找不到 {p.name[:40]},跳过")
                continue
            if not is_done(out, did):  # 断点续跑:已有产出就跳过
                pending.append((cat, p, did))
        print(f"{cat}: 共 {len(pdfs)} 篇,待跑 {len(pending)}")
        total += len(pending)
        # 每批使用同一个输出目录，不能跨类别。
        for i in range(0, len(pending), args.batch):
            batches.append(pending[i : i + args.batch])

    if not total:
        print("\n没有待解析的文档")
        return
    print(f"\n合计待跑 {total} 篇,每批 {args.batch} 篇,method={args.method}。开始…\n")

    t0 = time.time()
    if not shutil.which(args.mineru):
        ap.error("未找到 MinerU，请安装或传入 --mineru 路径")
    finished = 0
    for batch in batches:
        cat = batch[0][0]

        tmp = Path(tempfile.mkdtemp(prefix="b_", dir=str(TMP_ROOT)))
        try:
            for _, pdf, did in batch:
                os.link(pdf, tmp / f"{did}.pdf")  # 硬链接:零拷贝 + 短名
            result = subprocess.run(
                [
                    args.mineru,
                    "-p",
                    str(tmp),
                    "-o",
                    str(OUT_ROOT / cat),
                    "-b",
                    "pipeline",
                    "-l",
                    "ch",
                    "-m",
                    args.method,
                ],
                env=env,
                check=False,
                stdout=subprocess.DEVNULL,
                timeout=60 * 60,  # 一批最多 1 小时;卡死的不能拖死整个批处理
            )
            if result.returncode:
                print(f"MinerU 退出码 {result.returncode}，请检查 {cat} 批次")
        except subprocess.TimeoutExpired:
            print("  注意:该批超时(1小时),跳过继续 —— 未产出的会在下次重跑时重试")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        finished += len(batch)
        elapsed = time.time() - t0
        per = elapsed / finished
        eta = per * (total - finished)
        pct = finished / total * 100
        print(
            f"[{finished}/{total}] {pct:5.1f}% | 已用 {fmt(elapsed)} | "
            f"{per:.1f}秒/篇 | 预计还需 {fmt(eta)}"
        )

    print(f"\n处理结束，总耗时 {fmt(time.time() - t0)}")
    print(f"输出:{OUT_ROOT}")


if __name__ == "__main__":
    main()
