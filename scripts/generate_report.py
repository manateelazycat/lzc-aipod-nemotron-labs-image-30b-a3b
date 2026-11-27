#!/usr/bin/env python3
"""Generate Performance Comparison Report from 20-round Nsight optimization results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_markdown(data: dict) -> str:
    baseline = data["baseline"]
    rounds = data["rounds"]
    final = data.get("final", rounds[-1] if rounds else baseline)

    lines = [
        "# Nemotron-Labs-Image-30B-A3B AGX Thor (T5000) 20 轮 Nsight 性能优化对比报告",
        "",
        "## 1. 测试环境与基线口径",
        "",
        f"- **目标设备**: `192.168.1.199` (NVIDIA Jetson AGX Thor T5000, `sm_110a`, 122 GiB 统一内存, Driver `595.78`, CUDA `13.2`)",
        f"- **模型**: `nvidia/Nemotron-Labs-Image-30B-A3B` (revision `d7c2ba6a59a384080f0bdd5b1e846da03804cdd1`) + `Nemotron-Labs-Image-Tokenizer` (`l24sq_vit`)",
        f"- **推理引擎**: `vLLM 0.23.1` + `PyTorch 2.11.0+cu130`",
        f"- **固定测试口径**: 分辨率 `1024x1024`, `seed=42`, `max_tokens=4352`, 固定提示词 `\"{data.get('prompt', '')}\"`, 每轮预热 `{data.get('warmup', 1)}` 次 + 实测 `{data.get('runs', 3)}` 次取中位数",
        "- **独立剖析**: 每轮使用 `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` 单独采集，剖析样本不计入延迟统计",
        "",
        "## 2. 基线 vs 最终优化版对比",
        "",
        "| 指标 | 基线 (Round 0) | 最终优化版 (Round 20 / Final) | 变化 / 加速比 |",
        "|---|---:|---:|---:|",
    ]

    def pct(b, f, lower_is_better=True):
        if not b:
            return "—"
        if lower_is_better:
            sp = b / f if f else 0
            diff = (f - b) / b * 100
            return f"{diff:+.1f}% ({sp:.2f}x)"
        else:
            sp = f / b if b else 0
            diff = (f - b) / b * 100
            return f"{diff:+.1f}% ({sp:.2f}x)"

    lines.extend([
        f"| 端到端中位耗时 (ms) | {baseline['median_total_ms']:.2f} | **{final['median_total_ms']:.2f}** | {pct(baseline['median_total_ms'], final['median_total_ms'], True)} |",
        f"| vLLM 生成阶段耗时 (ms) | {baseline['median_generate_ms']:.2f} | **{final['median_generate_ms']:.2f}** | {pct(baseline['median_generate_ms'], final['median_generate_ms'], True)} |",
        f"| 生成吞吐 (tok/s) | {baseline['median_gen_tps']:.2f} | **{final['median_gen_tps']:.2f}** | {pct(baseline['median_gen_tps'], final['median_gen_tps'], False)} |",
        f"| L24SQ 解码耗时 (ms) | {baseline['median_decode_ms']:.2f} | **{final['median_decode_ms']:.2f}** | {pct(baseline['median_decode_ms'], final['median_decode_ms'], True)} |",
        f"| 后处理与 PNG 编码 (ms) | {baseline['median_postprocess_ms']:.2f} | **{final['median_postprocess_ms']:.2f}** | {pct(baseline['median_postprocess_ms'], final['median_postprocess_ms'], True)} |",
        f"| 模型加载耗时 (ms) | {baseline['load_ms']:.2f} | **{final['load_ms']:.2f}** | {pct(baseline['load_ms'], final['load_ms'], True)} |",
        f"| 峰值 UMA 占用 (GiB) | {baseline['max_uma_used_gb']:.2f} | **{final['max_uma_used_gb']:.2f}** | {final['max_uma_used_gb'] - baseline['max_uma_used_gb']:+.2f} GiB |",
        "",
        "## 3. 20 轮「Nsight 剖析 → 优化 → 复测」全量记录",
        "",
        "| 轮次 | 优化措施 | Nsight 关键瓶颈 | 端到端 (ms) | 生成 (ms) | 解码 (ms) | 吞吐 (tok/s) | UMA (GiB) | 状态 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
        f"| 0 | 基线 (Baseline) | {baseline.get('bottleneck', '初始配置')} | {baseline['median_total_ms']:.2f} | {baseline['median_generate_ms']:.2f} | {baseline['median_decode_ms']:.2f} | {baseline['median_gen_tps']:.2f} | {baseline['max_uma_used_gb']:.2f} | BASELINE |",
    ])

    for r in rounds:
        lines.append(
            f"| {r['round']} | {r['name']} | {r.get('bottleneck', '')} | "
            f"{r['median_total_ms']:.2f} | {r['median_generate_ms']:.2f} | {r['median_decode_ms']:.2f} | "
            f"{r['median_gen_tps']:.2f} | {r['max_uma_used_gb']:.2f} | {r.get('status', 'KEPT')} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()
    data = json.loads(Path(args.input_json).read_text())
    md = build_markdown(data)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md)
    print(f"Wrote {args.out_md}")


if __name__ == "__main__":
    main()
