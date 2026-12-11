"""对 swift infer 输出的 infer.jsonl 计算 BI-RADS 分类准确率。

解析每条记录的 `response`：优先匹配答案句
`The patient's BI-RADS category is <category>`，兼容 `Final BI-RADS: <category>`
形式；取最后一条匹配（思考块中可能出现候选结论）。无法解析的响应记为
无效预测并计入错误。输出总体 / 分医院 / 分 GT 类别准确率与预测分布，
并写 Markdown 报告。

用法：
    python code_model_training/scripts/py/eval_accuracy.py \
        --infer <ckpt>/eval/infer.jsonl \
        --gt <ckpt>/eval/sub200_input.jsonl \
        --report <ckpt>/eval/accuracy_report.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


VALID_CATEGORIES = {"1", "2", "3", "4", "4A", "4B", "4C", "5"}

# 类别顺序：4A/4B/4C 必须先于 4，避免把 4A 匹配成 4；5/3/2/1 顺序不影响结果
CATEGORY_ALTERNATION = "|".join(["4A", "4B", "4C", "5", "4", "3", "2", "1"])
ANSWER_RE = re.compile(
    r"(?:the patient's bi-rads category is|bi-rads category is|final bi-rads:)"
    rf"\s*({CATEGORY_ALTERNATION})",
    re.IGNORECASE,
)


def load_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 文件为记录列表。"""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_category(response: str) -> str | None:
    """从模型响应中解析 BI-RADS 类别；取最后一条匹配，解析失败返回 None。"""
    matches = ANSWER_RE.findall(response or "")
    if not matches:
        return None
    cat = matches[-1].upper()
    return cat if cat in VALID_CATEGORIES else None


def fmt_pct(num: int, denom: int) -> str:
    """格式化百分比（分母为 0 时显示 -）。"""
    return f"{num / denom * 100:.2f}%" if denom else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer", type=Path, required=True, help="swift infer 输出的 JSONL")
    parser.add_argument("--gt", type=Path, default=None, help="推理输入子集 JSONL（infer 缺 birads 字段时按顺序回退）")
    parser.add_argument("--report", type=Path, default=None, help="Markdown 报告输出路径（默认与 infer 同目录）")
    parser.add_argument("--baseline", type=Path, default=None, help="基线预测 JSON/JSONL（可选，用于同批样本对比）")
    parser.add_argument("--baseline-indices", type=Path, default=None, help="基线中与本次评测对应的原文件行号索引 JSON（含 indices 列表）")
    parser.add_argument("--baseline-name", type=str, default="baseline")
    args = parser.parse_args()

    infer_records = load_jsonl(args.infer)
    gt_records = load_jsonl(args.gt) if args.gt is not None else []

    n = len(infer_records)
    if n == 0:
        raise ValueError("infer.jsonl 为空")

    rows = []
    for i, rec in enumerate(infer_records):
        response = rec.get("response") or ""
        birads = rec.get("birads")
        if birads is None and i < len(gt_records):
            birads = gt_records[i].get("birads")
        if birads is None:
            raise ValueError(f"第 {i} 条缺少 ground truth `birads`，且 --gt 未提供或长度不足")
        hospital = rec.get("hospital") or (gt_records[i].get("hospital") if i < len(gt_records) else "") or ""
        pred = parse_category(response)
        rows.append({"gt": str(birads).strip().upper(), "pred": pred, "hospital": str(hospital), "response": response})

    total = len(rows)
    correct = sum(1 for r in rows if r["pred"] == r["gt"])
    invalid = sum(1 for r in rows if r["pred"] is None)

    # 分医院 / 分 GT 类别
    hospital_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0})
    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0})
    pred_counter: Counter[str] = Counter()
    for r in rows:
        hospital_stats[r["hospital"]]["n"] += 1
        cat_stats[r["gt"]]["n"] += 1
        if r["pred"] is not None:
            hospital_stats[r["hospital"]]["valid"] += 1
            cat_stats[r["gt"]]["valid"] += 1
            pred_counter[r["pred"]] += 1
            if r["pred"] == r["gt"]:
                hospital_stats[r["hospital"]]["correct"] += 1
                cat_stats[r["gt"]]["correct"] += 1

    report_path = args.report or (args.infer.parent / "accuracy_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# BI-RADS SFT 预测准确率报告",
        "",
        f"- 数据来源: `{args.infer}`",
        f"- 总样本数: **{total}**",
        f"- 有效预测: {total - invalid}",
        f"- 无效预测(计入错误): {invalid}",
        f"- **总体准确率: {fmt_pct(correct, total)}** ({correct}/{total})",
        "",
        "## 分医院指标",
        "",
        "| 医院 | 样本数 | 有效预测 | 无效预测 | 正确数 | 准确率 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for h in sorted(hospital_stats):
        s = hospital_stats[h]
        lines.append(
            f"| {h} | {s['n']} | {s['valid']} | {s['n'] - s['valid']} | "
            f"{s['correct']} | {fmt_pct(s['correct'], s['n'])} |"
        )
    lines += [
        "",
        "## 分 BI-RADS 类别准确率(按 ground truth 分组)",
        "",
        "| 类别 | 样本数 | 有效预测 | 无效预测 | 正确数 | 准确率 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in sorted(cat_stats):
        s = cat_stats[c]
        lines.append(
            f"| {c} | {s['n']} | {s['valid']} | {s['n'] - s['valid']} | "
            f"{s['correct']} | {fmt_pct(s['correct'], s['n'])} |"
        )
    lines += [
        "",
        "## 预测 vs GT 类别分布",
        "",
        "| 类别 | GT 样本数 | 预测样本数 |",
        "| --- | --- | --- |",
    ]
    for c in sorted(cat_stats):
        lines.append(f"| {c} | {cat_stats[c]['n']} | {pred_counter.get(c, 0)} |")

    # 可选：同一批记录上的基线对比（外部预测 JSON/JSONL + 子集行号索引）
    if args.baseline is not None and args.baseline_indices is not None:
        with args.baseline_indices.open("r", encoding="utf-8") as f:
            indices = json.load(f)["indices"]
        suffix = args.baseline.suffix
        if suffix == ".jsonl":
            baseline_records = load_jsonl(args.baseline)
        else:
            with args.baseline.open("r", encoding="utf-8") as f:
                baseline_records = json.load(f)
        if len(indices) != total:
            raise ValueError(f"基线索引数 {len(indices)} 与评测样本数 {total} 不一致")

        base_correct = 0
        base_valid = 0
        base_hosp: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0})
        base_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0})
        for i, row in zip(indices, rows):
            br = baseline_records[i]
            bpred = parse_category(br.get("response") or "")
            bgt = str(br.get("birads", row["gt"])).strip().upper()
            if bpred is not None:
                base_valid += 1
                if bpred == bgt:
                    base_correct += 1
            base_hosp[row["hospital"]]["n"] += 1
            base_cat[bgt]["n"] += 1
            if bpred is not None:
                base_hosp[row["hospital"]]["valid"] += 1
                base_cat[bgt]["valid"] += 1
                if bpred == bgt:
                    base_hosp[row["hospital"]]["correct"] += 1
                    base_cat[bgt]["correct"] += 1

        lines += [
            "",
            f"## 与 {args.baseline_name} 同 {total} 条对比（{args.baseline_indices.name}）",
            "",
            f"- SFT 总体准确率: {fmt_pct(correct, total)} ({correct}/{total})",
            f"- {args.baseline_name} 总体准确率: {fmt_pct(base_correct, total)} ({base_correct}/{total})",
            "",
            f"| 医院 | SFT 正确/样本 | {args.baseline_name} 正确/样本 |",
            "| --- | --- | --- |",
        ]
        for h in sorted(hospital_stats):
            lines.append(
                f"| {h} | {hospital_stats[h]['correct']}/{hospital_stats[h]['n']} | "
                f"{base_hosp[h]['correct']}/{base_hosp[h]['n']} |"
            )
        lines += [
            "",
            f"| 类别 | SFT 正确/样本 | {args.baseline_name} 正确/样本 |",
            "| --- | --- | --- |",
        ]
        for c in sorted(cat_stats):
            lines.append(f"| {c} | {cat_stats[c]['correct']}/{cat_stats[c]['n']} | {base_cat[c]['correct']}/{base_cat[c]['n']} |")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"总样本数: {total}  有效: {total - invalid}  无效: {invalid}")
    print(f"总体准确率: {fmt_pct(correct, total)} ({correct}/{total})")
    print(f"报告已写入: {report_path}")


if __name__ == "__main__":
    main()
