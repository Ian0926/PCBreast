"""pass@k 评测：单进程一次加载模型，批量多路采样，替代多次 swift infer。

一次加载模型，做两件事：
  1. greedy 解码（do_sample=False, temperature=0）→ pass@1
  2. temperature=1.0 采样 K 路（batch expand 到 B×K）→ 写 k1..kK.jsonl

用法（shell 调用，不手动执行）：
    torchrun --nproc_per_node=N \\
      -m code_model_training.scripts.py.eval_passk_multisample \\
      --val data/birads_test.jsonl \\
      --ckpt output/.../checkpoint-xxx \\
      --out output/.../eval \\
      --k 8 --seed-base 1100 \\
      --model-dir Models/Qwen3.5-2B \\
      --plugin code_model_training/birads_plugin/plugin.py \\
      --cfg code_model_training/configs/compressor.json \\
      --variant cot --max-new-tokens 4096 --enable-thinking true \\
      --bs 16

输出结构：
    {out}/pass@1/infer.jsonl           — greedy 单次（给 eval_accuracy.py）
    {out}/pass@{k}/k1..k{k}.jsonl      — 每份 K 路采样（给 eval_passk.py 合并）
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

# 环境设置（与 Qwen3.5-2B_sft.sh 推理阶段一致）
os.environ.setdefault("BIRADS_FORCE_TORCH_GDN", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch
from tqdm import tqdm
from swift.arguments import InferArguments
from swift.pipelines.utils import prepare_model_template
from swift.utils import remove_response


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, required=True, help="评测数据集 JSONL")
    parser.add_argument("--ckpt", type=Path, required=True, help="checkpoint 目录（含 adapter）")
    parser.add_argument("--out", type=Path, required=True, help="输出根目录（eval/）")
    parser.add_argument("--k", type=int, default=8, help="pass@k 采样次数")
    parser.add_argument("--seed-base", type=int, default=1000, help="采样随机种子基准")
    parser.add_argument("--model-dir", type=Path, required=True, help="基座模型目录")
    parser.add_argument("--plugin", type=Path, required=True, help="外部插件路径")
    parser.add_argument("--cfg", type=Path, required=True, help="compressor.json 配置")
    parser.add_argument("--variant", choices=["cot", "nocot"], default="cot")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--enable-thinking", type=str, default="true",
                        choices=["true", "false"])
    parser.add_argument("--bs", type=int, default=16, help="每 GPU 推理 batch size（greedy）")
    parser.add_argument("--limit", type=int, default=None, help="仅用前 N 条记录")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dist_init():
    """初始化分布式环境；非 torchrun 时返回 (0, 1)。"""
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.distributed.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world


def batch_volumes(encoded_list: list[dict]) -> dict:
    vols = [e["birads_volumes"] for e in encoded_list]
    grids = [e["birads_grid_thw"] for e in encoded_list]
    max_n = max(v.shape[0] for v in vols)
    padded = []
    for v in vols:
        if v.shape[0] < max_n:
            pad = torch.zeros((max_n - v.shape[0],) + v.shape[1:], dtype=v.dtype)
            v = torch.cat([v, pad], dim=0)
        padded.append(v)
    return {
        "birads_volumes": torch.stack(padded),
        "birads_grid_thw": torch.concat(grids, dim=0),
        "birads_num_volumes": torch.tensor([v.shape[0] for v in vols]),
    }


def build_model(args: argparse.Namespace, local_rank: int):
    infer_args = InferArguments(
        model=str(args.model_dir),
        model_type="birads_qwen3_5",
        template="birads_qwen3_5",
        external_plugins=[str(args.plugin)],
        adapters=[str(args.ckpt)],
        val_dataset=[str(args.val)],
        stream=False,
        result_path=str(args.out / "infer_run.jsonl"),
        torch_dtype=torch.bfloat16,
        attn_impl="sdpa",
        remove_unused_columns=False,
        use_chat_template=True,
        max_length=16384,
        max_new_tokens=args.max_new_tokens,
        enable_thinking=(args.enable_thinking == "true"),
    )
    model, template = prepare_model_template(infer_args)
    device = torch.device(f"cuda:{local_rank}")
    model = model.to(device)
    model.eval()
    return model, template


def generate_responses(
    model, template, records: list[dict],
    args: argparse.Namespace,
    local_rank: int, k: int, do_sample: bool, temperature: float, seed: int,
    desc: str = "",
) -> list[list[str]]:
    """对 records 生成 k 条响应，返回 [[resp_s1, ...], ...] 按 records 对齐。"""
    torch.manual_seed(seed)
    device = torch.device(f"cuda:{local_rank}")
    bs = args.bs if k == 1 else max(1, args.bs // k)
    n = len(records)
    all_responses: list[list[str]] = [None] * n
    pad_id = template.tokenizer.pad_token_id or template.tokenizer.eos_token_id or 0

    # 只让全局 rank 0 显示 tqdm 进度条，避免 torchrun 多进程进度条互相覆盖
    show_bar = int(os.environ.get("RANK", "0")) == 0
    for start in tqdm(range(0, n, bs), desc=desc, unit="batch",
                      dynamic_ncols=True, disable=not show_bar):
        batch_recs = records[start:start + bs]
        # 与 swift.cli.infer 一致：弹掉最后一条 assistant(GT) 答案，避免 GT 泄漏进 prompt。
        # 仅当最后一条是 assistant 时生效；纯 user 格式数据不受影响。
        for rec in batch_recs:
            remove_response(rec["messages"])
        encoded = [template.encode(rec, return_template_inputs=True) for rec in batch_recs]
        assert all(rec["messages"][-1]["role"] != "assistant" for rec in batch_recs), \
            "评测 prompt 不应包含 assistant(GT) 轮次，请检查数据格式"
        input_ids_list = [torch.tensor(e["input_ids"], dtype=torch.long) for e in encoded]
        max_len = max(x.shape[0] for x in input_ids_list)
        B = len(batch_recs)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_len), dtype=torch.long)
        # decoder-only 模型 batch 生成必须左填充（右填充会触发 transformers 警告
        # 且可能产生错误结果）；左填充下所有行真实内容都截止于 max_len，统一切片
        for i, ids in enumerate(input_ids_list):
            L = ids.shape[0]
            input_ids[i, max_len - L:] = ids
            attention_mask[i, max_len - L:] = 1
        feats = batch_volumes(encoded)
        if k > 1:
            input_ids = input_ids.repeat_interleave(k, dim=0)
            attention_mask = attention_mask.repeat_interleave(k, dim=0)
            vols = feats["birads_volumes"].repeat_interleave(k, dim=0)
            grids = feats["birads_grid_thw"].repeat_interleave(k, dim=0)
            nvols = feats["birads_num_volumes"].repeat_interleave(k, dim=0)
        else:
            vols = feats["birads_volumes"]
            grids = feats["birads_grid_thw"]
            nvols = feats["birads_num_volumes"]
        kwargs = dict(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            birads_volumes=vols.to(device),
            birads_grid_thw=grids.to(device),
            birads_num_volumes=nvols.to(device),
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
            do_sample=do_sample,
            temperature=temperature,
            pad_token_id=pad_id,
        )
        with torch.no_grad():
            out = model.generate(**kwargs)
        for i in range(B):
            rec_responses = []
            for s in range(k):
                idx = i * k + s
                gen_tokens = out[idx, max_len:]
                resp = template.tokenizer.decode(gen_tokens, skip_special_tokens=True)
                rec_responses.append(resp)
            all_responses[start + i] = rec_responses
        del input_ids, attention_mask, vols, grids, nvols, out
        torch.cuda.empty_cache()
    return all_responses


def write_shard(out_dir: Path, base_name: str, rank: int,
                records: list[dict], responses: list[list[str]]) -> None:
    """写 {base_name}.r{rank}.jsonl，每行 {**record, "response": ...}。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{base_name}.r{rank}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for rec, resps in zip(records, responses):
            row = {**rec, "response": resps[0]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_shard_multi(out_dir: Path, base_name: str, rank: int,
                      records: list[dict], responses: list[list[str]]) -> None:
    """写 {base_name}{s}.r{rank}.jsonl，s=1..len(responses[0])。"""
    k = len(responses[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in range(1, k + 1):
        path = out_dir / f"{base_name}{s}.r{rank}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec, resps in zip(records, responses):
                row = {**rec, "response": resps[s - 1]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_shards(out_dir: Path, base_name: str, world_size: int, n_total: int) -> None:
    """合并所有 .r{rank}.jsonl 为 {base_name}.jsonl。"""
    rows = [None] * n_total
    for rank in range(world_size):
        shard_path = out_dir / f"{base_name}.r{rank}.jsonl"
        if not shard_path.exists():
            continue
        with open(shard_path, "r", encoding="utf-8") as f:
            shard = [json.loads(line) for line in f if line.strip()]
        for within, rec in enumerate(shard):
            g = rank + within * world_size
            if g < n_total:
                rows[g] = rec
    merged_path = out_dir / f"{base_name}.jsonl"
    with open(merged_path, "w", encoding="utf-8") as f:
        for rec in rows:
            if rec is None:
                # 无分片对应的位置（如 --limit < GPU 数），跳过避免写 null 行
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for rank in range(world_size):
        p = out_dir / f"{base_name}.r{rank}.jsonl"
        if p.exists():
            p.unlink()


def clean_stale_shards(out: Path, k: int) -> None:
    """清理上次中断运行残留的分片文件，避免被本次合并误读取。"""
    for pat in (out / "pass@1" / "infer.r*.jsonl",
                *[out / f"pass@{k}" / f"k{s}.r*.jsonl" for s in range(1, k + 1)]):
        for p in glob.glob(str(pat)):
            try:
                os.remove(p)
            except OSError:
                pass


def main() -> None:
    args = parse_args()
    os.environ["BI_RADS_CFG"] = str(args.cfg)

    records = load_jsonl(args.val)
    if args.limit:
        records = records[:args.limit]
    n_total = len(records)
    clean_stale_shards(args.out, args.k)

    rank, world_size = dist_init()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # 加载模型（一次，全进程共享）
    model, template = build_model(args, local_rank)

    # ---- Phase A: pass@1 (greedy) ----
    infer_dir = args.out / "pass@1"
    local_records = [records[i] for i in range(rank, n_total, world_size)]
    if local_records:
        resps = generate_responses(
            model, template, local_records, args, local_rank,
            k=1, do_sample=False, temperature=0, seed=42, desc="pass@1 (greedy)")
        write_shard(infer_dir, "infer", rank, local_records, resps)

    # ---- Phase B: pass@K (sampled, temperature=1.0) ----
    sample_dir = args.out / f"pass@{args.k}"
    if local_records:
        resps = generate_responses(
            model, template, local_records, args, local_rank,
            k=args.k, do_sample=True, temperature=1.0, seed=args.seed_base,
            desc=f"pass@{args.k} (sample ×{args.k})")
        write_shard_multi(sample_dir, "k", rank, local_records, resps)

    # ---- 合并分片 ----
    if world_size > 1:
        torch.distributed.barrier()

    if rank == 0:
        merge_shards(infer_dir, "infer", world_size, n_total)
        for s in range(1, args.k + 1):
            merge_shards(sample_dir, f"k{s}", world_size, n_total)
        n_greedy = len(load_jsonl(infer_dir / "infer.jsonl"))
        n_sample = len(load_jsonl(sample_dir / "k1.jsonl"))
        print(f"[DONE] pass@1: {infer_dir}/infer.jsonl ({n_greedy} rows)")
        print(f"[DONE] pass@{args.k}: {sample_dir}/k1..k{args.k}.jsonl "
              f"({n_sample} rows each)")

    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()