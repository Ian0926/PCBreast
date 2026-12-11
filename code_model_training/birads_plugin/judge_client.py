#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BI-RADS GRPO rubric 对齐度 judge（API 后端）。

每个 GRPO 进程的并发数由 JUDGE_MAX_WORKERS 控制（默认 8）。配置优先取环境变量，
其次取仓库根目录 .env。以下三项均必填，缺失或为空白时初始化报错。
  - JUDGE_API_KEY     API 密钥
  - JUDGE_BASE_URL    兼容 Chat Completions 的 API 基础地址（包含服务商要求的版本前缀）
  - JUDGE_MODEL       模型名

公共行为：
- 磁盘缓存：key = md5(candidate|reference)，同 rollout 内重复样本 / 重启续训直接命中
- 两次尝试均失败时返回 None（reward 侧记 rubric=0，不打断训练）
- 空 candidate/reference 不调 API，直接返回 None
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------- .env 加载（进程内只加载一次） ----------------
_lock = threading.Lock()
_env_loaded = False


def _load_env() -> None:
    global _env_loaded
    with _lock:
        if _env_loaded:
            return
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
        _env_loaded = True


# ---------------- thinking 剥离（与训练数据 gt_cot 的预处理一致） ----------------
TAIL_RE = re.compile(
    r"\n?\s*(?:Final\s+BI[- ]?RADS\s*:\s*\d.*|The patient's BI-RADS category is\s*\d.*)$",
    re.IGNORECASE | re.S,
)
THINK_RE = re.compile(
    r"^(?:thinking| thinking)\s*\n?(.*?)(?:\n\s*(?: response|/\s*think)|\n?\s*The patient's BI-RADS|\Z)",
    re.IGNORECASE | re.S,
)


def strip_thinking(text: str) -> str:
    """剥离 thinking 包装与尾部答案句，只留推理正文"""
    t = (text or "").strip()
    m = THINK_RE.match(t)
    body = m.group(1) if m and m.group(1).strip() else t
    body = TAIL_RE.sub("", body)
    return body.strip()


# ---------------- rubric 打分 prompt ----------------
JUDGE_SYSTEM = """\
You are a radiology quality-control reviewer. You compare two English breast-MRI reports:
- Candidate (A): a model-generated reasoning narrative.
- Reference (B): the ground-truth reasoning narrative derived from the clinical report.

Judge how faithfully A reflects the lesion-characterization facts stated in B across THREE dimensions:

1. **morphology** (0-3): shape, margins, spiculation, lobulation, boundary.
2. **kinetics** (0-3): dynamic enhancement curve type (persistent/type I, plateau/type II, washout/type III) and enhancement pattern.
3. **signal** (0-3): T1/T2/DWI/STIR signal characteristics and ADC values.

Scoring rubric (per dimension):
- 3 = fully aligned: A states the same facts as B (same curve type, same signal pattern, same morphology), no missing key assertion, no fabrication.
- 2 = partially aligned: main facts match, but some lesions/values differ or a secondary assertion is missing/added.
- 1 = vague/tangential: A only mentions the dimension in generic terms ("kinetics assessed", "signals reviewed") without concrete matching assertions.
- 0 = contradictory/fabricated: A states facts opposite to B (e.g. B says persistent, A says washout), or A fabricates specific features that B does not contain (e.g. restricted diffusion / irregular margins absent from B).

Rules:
- Fabrication (A claims a specific feature absent from B) is scored 0 for that dimension; a mere omission is at most 2.
- WHOLE-TEXT COVERAGE: You MUST examine every paragraph and sentence of A, including its final paragraphs, before scoring. Do not skip trailing content. If A contains ANY lesion or feature assertion (e.g. an extra lesion, irregular margins, restricted diffusion, a curve type, an ADC value) that does not appear in B, that is fabrication and the affected dimension is 0, even when the rest of A closely matches B.
- You MUST quote the exact phrases from A and B that support the score as evidence. Do not introduce terms that appear in neither text.
- Output ONLY a JSON object (no markdown):
{"morphology": <0-3>, "kinetics": <0-3>, "signal": <0-3>,
 "evidence": {"morphology": "A says '...', B says '...'", "kinetics": "...", "signal": "..."},
 "summary": "one-sentence overall assessment"}
"""


# ---------------- 单次 API 调用 ----------------
_TIMEOUT = 180  # 单次 API 请求超时（秒）


class AlignmentJudge:
    """线程池 + 磁盘缓存 + 重试的 API judge"""

    def __init__(
        self,
        model: str | None = None,
        max_workers: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        _load_env()
        missing = [
            key for key in ("JUDGE_API_KEY", "JUDGE_BASE_URL", "JUDGE_MODEL")
            if not os.environ.get(key, "").strip()
        ]
        if missing:
            raise RuntimeError(
                f"缺少 judge API 配置: {', '.join(missing)}"
                "（请设置环境变量，或填写仓库根目录 .env，见 .env.example）"
            )
        self.model = model or os.environ["JUDGE_MODEL"].strip()
        self.max_workers = max_workers or int(os.environ.get("JUDGE_MAX_WORKERS", "8"))
        self.api_key = os.environ["JUDGE_API_KEY"].strip()
        base_url = os.environ["JUDGE_BASE_URL"].strip().rstrip("/")
        self.chat_url = f"{base_url}/chat/completions"

        cache_dir = cache_dir or Path(
            os.environ.get("JUDGE_CACHE_DIR", str(PROJECT_ROOT / "tmp/judge_cache"))
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_fp = cache_dir / "judge_cache.jsonl"
        self._cache: dict[str, dict] = {}
        self._cache_lock = threading.Lock()
        self._load_cache()

    # ---------- 缓存 ----------
    def _load_cache(self) -> None:
        if not self.cache_fp.exists():
            return
        with self.cache_fp.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["value"]
                except Exception:
                    continue

    @staticmethod
    def _key(cand: str, ref: str) -> str:
        return hashlib.md5((cand + "\x00" + ref).encode("utf-8")).hexdigest()

    def _save_cache(self, key: str, value: dict) -> None:
        with self._cache_lock:
            self._cache[key] = value
            line = json.dumps({"key": key, "value": value}, ensure_ascii=False)
            with self.cache_fp.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    # ---------- 单次 API 调用 ----------
    def _call_api(self, cand: str, ref: str) -> dict | None:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        "Candidate (A - model-generated):\n<A>\n" + cand[:6000]
                        + "\n</A>\n\nReference (B - ground truth):\n<B>\n" + ref[:6000]
                        + "\n</B>\n\nFollow the rubric in the system prompt and return the JSON only."
                    ),
                },
            ],
            "max_tokens": 4096,
            "temperature": 0.2,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for _ in range(2):  # 共 2 次尝试（1 次重试）；仍失败返回 None → rubric 记 0
            try:
                resp = requests.post(self.chat_url, json=payload, headers=headers, timeout=_TIMEOUT)
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                if not content:  # 兜底：thinking 模型可能只返回 reasoning_content
                    content = (msg.get("reasoning_content") or "").strip()
            except Exception:
                continue
            if not content.strip():
                continue
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                continue
            try:
                out = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            dims = {d: out.get(d) for d in ("morphology", "kinetics", "signal")}
            if all(isinstance(v, int) and 0 <= v <= 3 for v in dims.values()):
                return dims
        return None

    # ---------- 批量打分 ----------
    def align_batch(self, cands: list[str], refs: list[str]) -> list[dict | None]:
        """逐条返回 {morphology, kinetics, signal} 或 None（空输入/失败）"""
        import time

        t0 = time.time()
        n = len(cands)
        assert len(refs) == n, (len(cands), len(refs))
        out: list[dict | None] = [None] * n
        todo: list[tuple[int, str, str]] = []
        for i, (c, r) in enumerate(zip(cands, refs)):
            c = strip_thinking(c)
            r = (r or "").strip()
            if not c or not r:
                out[i] = None
                continue
            key = self._key(c, r)
            with self._cache_lock:
                if key in self._cache:
                    out[i] = self._cache[key]
                    continue
            todo.append((i, c, r))

        n_skip = len(cands) - len(todo)
        n_hit = 0
        n_miss = 0
        if todo:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futures = {ex.submit(self._call_api, c, r): (i, c, r) for i, c, r in todo}
                for fut in as_completed(futures):
                    i, c, r = futures[fut]
                    try:
                        val = fut.result()
                    except Exception:
                        val = None
                    if val is not None:
                        out[i] = val
                        n_hit += 1
                        self._save_cache(self._key(c, r), val)
                    else:
                        n_miss += 1
            if n_miss > 0:
                # 低频告警：judge 失败记 rubric=0（不打断训练），便于监控 API 健康度
                import logging

                logging.getLogger(__name__).warning(
                    "judge: %d/%d 条打分失败（API/解析），rubric 记 0", n_miss, len(todo)
                )
        # 耗时落盘（训练中用于监控 judge 对 rollout 的时间贡献）
        elapsed = round(time.time() - t0, 2)
        timing = {
            "ts": round(t0, 2),
            "n": n, "skip": n_skip, "judged": len(todo),
            "hit": n_hit, "miss": n_miss,
            "max_workers": self.max_workers, "elapsed_s": elapsed,
        }
        try:
            with (self.cache_fp.parent / "judge_timing.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return out
