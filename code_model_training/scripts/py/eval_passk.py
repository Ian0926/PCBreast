"""pass@k 评测:合并多份采样推理结果并计算 BI-RADS 分类准确率。

pass@k 语义:对每个样本,在 k 份独立采样中,**任一**预测正确
即算该样本通过;准确率 = 通过样本数 / 总样本数。这是一种"覆盖率"度量,
衡量正确答案是否落在 k 次采样范围内。

每份 `k{i}.jsonl` 为一次 `swift infer` 输出（记录自带 `birads` ground truth 与
`hospital`）,多条输入按顺序一一对应。解析逻辑复用 `eval_accuracy.py` 的
`parse_category`（答案句 `The patient's BI-RADS category is <category>`,
兼容 `Final BI-RADS: <category>`;4A/4B/4C 先于 4 匹配）。

同时输出嵌套 pass@4/pass@8:
  - pass@4   = 只用前 4 份采样（若有）
  - pass@k   = 用全部 k 份采样
当传入 8 份采样时输出 pass@4 与 pass@8;传 4 份时仅输出 pass@4。
pass@1（greedy 单次推理）由 `eval_accuracy.py` 在独立目录 `pass@1/` 中评测,
不在此计算（采样的第 1 份与 greedy 结果不同,混在一起易混淆）。

用法:
    python code_model_training/scripts/py/eval_passk.py \
        --infer <ckpt>/eval/pass@8/k1.jsonl <ckpt>/eval/pass@8/k2.jsonl ... \
        --gt <ckpt>/eval/pass@8/k1.jsonl \
        --out <ckpt>/eval/pass@8
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 保证同目录 import eval_accuracy（任意 CWD 下可用）
from eval_accuracy import parse_category


def load_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 文件为记录列表。"""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt_pct(num: int, denom: int) -> str:
    """格式化百分比（分母为 0 时显示 -）。"""
    return f"{num / denom * 100:.2f}%" if denom else "-"


def merge_responses(files: list[Path], gt_records: list[dict]) -> list[dict]:
    """按行对齐多份采样,返回每个样本的预测集合与 ground truth。

    每份文件的第 i 行对应同一样本;样本的 ground truth 取第一份文件的 `birads`,
    缺省时取 --gt 的第 i 条。返回:
        [{"gt", "hospital", "preds": {预测值集合}, "responses": [各份文本]}]
    """
    sampled = [load_jsonl(p) for p in files]
    n = len(sampled[0])
    if any(len(recs) != n for recs in sampled):
        raise ValueError(
            f"各份采样行数不一致: {[len(recs) for recs in sampled]}"
        )

    rows = []
    for i in range(n):
        responses = [recs[i].get("response") or "" for recs in sampled]
        birads = sampled[0][i].get("birads")
        if birads is None and i < len(gt_records):
            birads = gt_records[i].get("birads")
        if birads is None:
            raise ValueError(f"第 {i} 条缺少 ground truth `birads`")
        hospital = (sampled[0][i].get("hospital")
                    or (gt_records[i].get("hospital") if i < len(gt_records) else "")
                    or "")
        preds = {p for p in (parse_category(r) for r in responses) if p is not None}
        rows.append({
            "gt": str(birads).strip().upper(),
            "hospital": str(hospital),
            "preds": preds,
            "responses": responses,
        })
    return rows


def build_report(rows: list[dict], total_k: int, out_dir: Path) -> None:
    """对全量 rows（含全部采样）写出嵌套的 pass@k 报告。

    pass@1（greedy 单次推理）在独立目录 `pass@1/` 中单独评测,不在此计算——
    采样的第 1 份与 greedy 结果不同,单独报告容易与 pass@1 混淆。
    total_k=8 时输出 pass@4 与 pass@8;total_k=4 时仅输出 pass@4。
    """
    total = len(rows)
    report_ks = [k for k in (4, 8) if total_k >= k]
    # rows 已含全部采样的 preds 并集;通过截断每份响应来模拟前 k 份
    eval_sets = {}
    for k in report_ks:
        trun = []
        for r in rows:
            preds = {
                parse_category(resp)
                for resp in r["responses"][:k]
                if parse_category(resp) is not None
            }
            trun.append({**r, "preds": preds})
        eval_sets[k] = trun

    lines = [
        "# BI-RADS pass@k 评测报告",
        "",
        f"- 数据来源: `{out_dir}`（{total_k} 份独立采样 forward k1..k{total_k}.jsonl）",
        f"- 总样本数: **{total}**",
        f"- 采样方式: temperature=1.0 单进程批量采样 {total_k} 路（模型只加载一次）；样本在任一份中预测正确即通过",
        f"- 说明: pass@1（greedy 单次推理）见 `../pass@1/accuracy_report.md`",
        "",
    ]

    for k in report_ks:
        rows_k = eval_sets[k]
        correct = sum(1 for r in rows_k for p in r["preds"] if p == r["gt"])
        invalid = sum(1 for r in rows_k if not r["preds"])
        lines += [
            f"## pass@{k}",
            "",
            f"- 有效预测样本: {total - invalid}（每份均有有效预测）",
            f"- 至少一份无有效预测（计入未通过）: {invalid}",
            f"- **pass@{k} 准确率: {fmt_pct(correct, total)}** ({correct}/{total})",
            "",
            "### 分医院 (pass@{}):".format(k),
            "",
            "| 医院 | 样本数 | 通过数 | pass@k |",
            "| --- | --- | --- | --- |",
        ]
        hosp: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
        for r in rows_k:
            h = r["hospital"]
            hosp[h]["n"] += 1
            if any(p == r["gt"] for p in r["preds"]):
                hosp[h]["correct"] += 1
        for h in sorted(hosp):
            s = hosp[h]
            lines.append(f"| {h} | {s['n']} | {s['correct']} | {fmt_pct(s['correct'], s['n'])} |")
        lines += [
            "",
            "### 分 BI-RADS 类别 (pass@{}，按 ground truth 分组):".format(k),
            "",
            "| 类别 | 样本数 | 通过数 | pass@k |",
            "| --- | --- | --- | --- |",
        ]
        cats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
        for r in rows_k:
            c = r["gt"]
            cats[c]["n"] += 1
            if any(p == r["gt"] for p in r["preds"]):
                cats[c]["correct"] += 1
        for c in sorted(cats):
            s = cats[c]
            lines.append(f"| {c} | {s['n']} | {s['correct']} | {fmt_pct(s['correct'], s['n'])} |")
        lines.append("")

    report_path = out_dir / "accuracy_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # 写合并明细（每样本 GT / 医院 / 各份预测）
    detail_path = out_dir / "merge_detail.jsonl"
    with detail_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "gt": r["gt"],
                "hospital": r["hospital"],
                "preds": sorted(r["preds"]),
            }, ensure_ascii=False) + "\n")
    print(f"报告已写入: {report_path}")

    for k in report_ks:
        c = sum(1 for r in eval_sets[k] for p in r["preds"] if p == r["gt"])
        print(f"pass@{k}: {fmt_pct(c, total)} ({c}/{total})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--infer", type=Path, nargs="+", required=True,
                        help="多份采样推理 JSONL（k1.jsonl k2.jsonl ...，顺序即采样顺序）")
    parser.add_argument("--gt", type=Path, default=None,
                        help="ground truth JSONL（第一份 infer 缺 birads 时按序回退）")
    parser.add_argument("--out", type=Path, default=None,
                        help="输出目录（默认取第一份 infer 的父目录）")
    args = parser.parse_args()

    files = args.infer
    gt_records = load_jsonl(args.gt) if args.gt is not None else []
    out_dir = args.out or files[0].parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = merge_responses(files, gt_records)
    build_report(rows, len(files), out_dir)


if __name__ == "__main__":
    main()
