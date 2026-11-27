#!/usr/bin/env python3
"""Benchmark & correctness harness for Nemotron-Labs-Image-30B-A3B on AGX Thor."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


DEFAULT_PROMPT = "A cinematic photograph of a red fox in a snowy pine forest at dawn."


def read_uma_used_gb() -> float:
    meminfo = {}
    with open("/proc/meminfo") as f:
        for line in f:
            parts = line.split(":")
            if len(parts) == 2:
                val = parts[1].strip().split()[0]
                meminfo[parts[0]] = int(val)
    total_kb = meminfo.get("MemTotal", 0)
    avail_kb = meminfo.get("MemAvailable", 0)
    return round((total_kb - avail_kb) / (1024 * 1024), 2)


def run_one(prompt: str, width: int, height: int, seed: int) -> dict:
    assert server._TOKENIZER is not None
    assert server._GENERATOR is not None
    assert server._DECODER is not None

    from vllm import SamplingParams

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    server._nvtx_push("tokenize_prompt")
    messages = [
        {"role": "system", "content": server.SYSTEM_PROMPT},
        {"role": "user", "content": f"Generate a {width}x{height} image.\n\n{prompt}"},
    ]
    prompt_token_ids = server._TOKENIZER.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors=None,
    )
    server._nvtx_pop()

    t_gen0 = time.perf_counter()
    server._nvtx_push("vllm_generate")
    sampling = SamplingParams(
        temperature=float(os.environ.get("NEMOTRON_TEMP", "0.9")),
        top_p=float(os.environ.get("NEMOTRON_TOP_P", "1.0")),
        top_k=int(os.environ.get("NEMOTRON_TOP_K", "-1")),
        max_tokens=4352,
        seed=seed,
        n=1,
        skip_special_tokens=False,
        detokenize=False,
        stop_token_ids=[server._IMAGE_END_ID],
    )
    result = server._GENERATOR.generate(
        [{"prompt_token_ids": prompt_token_ids}],
        sampling,
        use_tqdm=False,
    )[0]
    generated_token_ids = list(result.outputs[0].token_ids)
    server._nvtx_pop()
    torch.cuda.synchronize()
    t_gen1 = time.perf_counter()

    server._nvtx_push("extract_codes")
    codes, grid_size = server.extract_l24sq_codes(generated_token_ids, width, height)
    server._nvtx_pop()

    t_dec0 = time.perf_counter()
    server._nvtx_push("l24sq_decode")
    indices = torch.tensor(codes, dtype=torch.long, device="cuda:0")
    sdpa_ctx = (
        torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.CUDNN_ATTENTION])
        if server._env_bool("NEMOTRON_CUDNN_SDPA", False)
        else torch.inference_mode()
    )
    with torch.inference_mode(), sdpa_ctx:
        if server._env_bool("NEMOTRON_DECODER_COMPILE", False):
            torch.compiler.cudagraph_mark_step_begin()
        if hasattr(server._DECODER, "pack_decode") and os.environ.get("NEMOTRON_DECODER_MODE", "batch") == "pack":
            decoded = server._DECODER.pack_decode(indices_list=[indices], grid_sizes=[grid_size])[0]
        else:
            decoded = server._DECODER.batch_decode(indices=indices.unsqueeze(0), padded_grid_size=grid_size, grid_sizes=[grid_size])[0]
    server._nvtx_pop()
    torch.cuda.synchronize()
    t_dec1 = time.perf_counter()

    t_post0 = time.perf_counter()
    server._nvtx_push("postprocess_png")
    pixels = (
        ((decoded.float().clamp(-1, 1) + 1) / 2 * 255)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
    )
    buf = io.BytesIO()
    compress_level = int(os.environ.get("NEMOTRON_PNG_COMPRESS_LEVEL", "1"))
    Image.fromarray(pixels).save(buf, format="PNG", compress_level=compress_level)
    png_bytes = buf.getvalue()
    server._nvtx_pop()
    t_post1 = time.perf_counter()

    # Correctness check
    img = Image.open(io.BytesIO(png_bytes))
    arr = np.asarray(img)
    assert img.size == (width, height), f"Wrong size {img.size}"
    assert float(arr.std()) > 5.0, f"Image appears blank/constant: std={arr.std()}"

    gen_ms = (t_gen1 - t_gen0) * 1000.0
    dec_ms = (t_dec1 - t_dec0) * 1000.0
    post_ms = (t_post1 - t_post0) * 1000.0
    total_ms = (t_post1 - t0) * 1000.0
    n_gen = len(generated_token_ids)
    return {
        "total_ms": round(total_ms, 2),
        "generate_ms": round(gen_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "postprocess_ms": round(post_ms, 2),
        "prompt_tokens": len(prompt_token_ids),
        "generated_tokens": n_gen,
        "gen_tps": round(n_gen / (gen_ms / 1000.0), 2),
        "png_bytes": len(png_bytes),
        "pixel_std": round(float(arr.std()), 2),
        "uma_used_gb": read_uma_used_gb(),
        "png_data": png_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--save-image", default="")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--nsys-mode", action="store_true")
    args = parser.parse_args()

    t_load0 = time.perf_counter()
    server.load_models()
    torch.cuda.synchronize()
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    for i in range(args.warmup):
        w_res = run_one(args.prompt, args.width, args.height, args.seed + i)
        print(f"[warmup {i+1}] total={w_res['total_ms']}ms gen={w_res['generate_ms']}ms ({w_res['gen_tps']} tok/s) dec={w_res['decode_ms']}ms post={w_res['postprocess_ms']}ms", flush=True)

    if args.nsys_mode:
        torch.cuda.cudart().cudaProfilerStart()
        res = run_one(args.prompt, args.width, args.height, args.seed)
        torch.cuda.cudart().cudaProfilerStop()
        res.pop("png_data", None)
        print("NSYS_RUN:", json.dumps(res), flush=True)
        return

    samples = []
    saved = False
    for i in range(args.runs):
        res = run_one(args.prompt, args.width, args.height, args.seed + i)
        png_data = res.pop("png_data")
        if args.save_image and not saved:
            Path(args.save_image).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_image).write_bytes(png_data)
            saved = True
        samples.append(res)
        print(f"[run {i+1}/{args.runs}] total={res['total_ms']}ms gen={res['generate_ms']}ms ({res['gen_tps']} tok/s) dec={res['decode_ms']}ms post={res['postprocess_ms']}ms uma={res['uma_used_gb']}GB", flush=True)

    summary = {
        "load_ms": load_ms,
        "runs": args.runs,
        "warmup": args.warmup,
        "median_total_ms": round(statistics.median(s["total_ms"] for s in samples), 2),
        "median_generate_ms": round(statistics.median(s["generate_ms"] for s in samples), 2),
        "median_decode_ms": round(statistics.median(s["decode_ms"] for s in samples), 2),
        "median_postprocess_ms": round(statistics.median(s["postprocess_ms"] for s in samples), 2),
        "median_gen_tps": round(statistics.median(s["gen_tps"] for s in samples), 2),
        "max_uma_used_gb": max(s["uma_used_gb"] for s in samples),
        "samples": samples,
    }
    print("SUMMARY:", json.dumps(summary), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
