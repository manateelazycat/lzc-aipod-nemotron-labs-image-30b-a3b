#!/usr/bin/env python3
"""Nemotron-Labs-Image-30B-A3B inference server (vLLM + L24SQViT) for AI Pod."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_ID = os.environ.get("NEMOTRON_IMAGE_MODEL_ID", "Nemotron-Labs-Image-30B-A3B")
MODEL_DIR = Path(os.environ.get("NEMOTRON_IMAGE_MODEL_DIR", "/model")).resolve()
DECODER_DIR = Path(os.environ.get("NEMOTRON_IMAGE_DECODER_DIR", str(MODEL_DIR / "Nemotron-Labs-Image-Tokenizer"))).resolve()
PORT = int(os.environ.get("PORT", os.environ.get("AIPOD_METRICS_PORT", "18490")))
PATCH_SIZE = 16

SYSTEM_PROMPT = (
    "Generate an image matching the requested resolution by detailing the color, "
    "quantity, text, shape, size, texture, spatial relationships of the objects "
    "and background."
)

_STATE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_READY = False
_REQUESTS_TOTAL = 0
_WORK_TOTAL = 0

_TOKENIZER: Any = None
_GENERATOR: Any = None
_DECODER: Any = None
_IMAGE_END_ID: int | None = None
_IMAGE_START_ID: int | None = None
_VISUAL_ROW_ID: int | None = None
_VISION_START_ID: int = 0
_VISION_END_ID: int = 0


def _nvtx_push(name: str) -> None:
    try:
        torch.cuda.nvtx.range_push(name)
    except Exception:
        pass


def _nvtx_pop() -> None:
    try:
        torch.cuda.nvtx.range_pop()
    except Exception:
        pass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def extract_l24sq_codes(token_ids: list[int], width: int, height: int) -> tuple[list[int], tuple[int, int]]:
    """Validate one generated image block and return codebook indices."""
    assert _TOKENIZER is not None
    try:
        start = token_ids.index(_IMAGE_START_ID)
        end = token_ids.index(_IMAGE_END_ID, start + 1)
    except ValueError as exc:
        raise RuntimeError("Generation did not contain a complete image block") from exc

    prefix_ids: list[int] = []
    rows: list[list[int]] = []
    current_row: list[int] | None = None
    for token_id in token_ids[start + 1 : end]:
        if token_id == _VISUAL_ROW_ID:
            if current_row is not None:
                rows.append(current_row)
            current_row = []
        elif _VISION_START_ID <= token_id < _VISION_END_ID:
            if current_row is None:
                raise RuntimeError("Visual token appeared before the first row marker")
            current_row.append(token_id - _VISION_START_ID)
        elif current_row is None:
            prefix_ids.append(token_id)
        else:
            raise RuntimeError("Non-visual token appeared inside the image grid")
    if current_row is not None:
        rows.append(current_row)

    size_header = _TOKENIZER.decode(prefix_ids, skip_special_tokens=False)
    match = re.search(r"height=(\d+)\s+width=(\d+)", size_header)
    if match is None:
        raise RuntimeError("Generation did not contain a valid size header")
    generated_height, generated_width = map(int, match.groups())
    if (generated_height, generated_width) != (height, width):
        raise RuntimeError(
            f"Generated size {(generated_width, generated_height)} does not match requested {(width, height)}"
        )

    expected_grid = (height // PATCH_SIZE, width // PATCH_SIZE)
    if len(rows) != expected_grid[0] or any(len(row) != expected_grid[1] for row in rows):
        raise RuntimeError(
            f"Generated visual-token grid {(len(rows), len(rows[0]) if rows else 0)} != expected {expected_grid}"
        )

    codes = [code for row in rows for code in row]
    return codes, expected_grid


def load_models() -> None:
    global _READY, _TOKENIZER, _GENERATOR, _DECODER
    global _IMAGE_END_ID, _IMAGE_START_ID, _VISUAL_ROW_ID, _VISION_START_ID, _VISION_END_ID

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    _TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    _IMAGE_START_ID = int(_TOKENIZER.convert_tokens_to_ids("<|img_start|>"))
    _IMAGE_END_ID = int(_TOKENIZER.convert_tokens_to_ids("<|img_end|>"))
    _VISUAL_ROW_ID = int(_TOKENIZER.convert_tokens_to_ids("<|vis_row|>"))
    vision = _TOKENIZER.unitron_token_ranges["vision"]
    _VISION_START_ID = int(vision["start_id"])
    _VISION_END_ID = int(vision["end_id"])

    llm_kwargs: dict[str, Any] = {
        "model": str(MODEL_DIR),
        "tokenizer": str(MODEL_DIR),
        "trust_remote_code": True,
        "tensor_parallel_size": int(os.environ.get("NEMOTRON_TP_SIZE", "1")),
        "dtype": os.environ.get("NEMOTRON_DTYPE", "bfloat16"),
        "max_model_len": int(os.environ.get("NEMOTRON_MAX_MODEL_LEN", "6144")),
        "gpu_memory_utilization": float(os.environ.get("NEMOTRON_GPU_MEM_UTIL", "0.78")),
        "enforce_eager": _env_bool("NEMOTRON_ENFORCE_EAGER", False),
        "max_num_seqs": int(os.environ.get("NEMOTRON_MAX_NUM_SEQS", "4")),
        "max_num_batched_tokens": int(os.environ.get("NEMOTRON_MAX_NUM_BATCHED_TOKENS", "4096")),
        "seed": int(os.environ.get("NEMOTRON_SEED", "42")),
    }
    moe_backend = os.environ.get("NEMOTRON_MOE_BACKEND", "triton").strip()
    if moe_backend:
        llm_kwargs["moe_backend"] = moe_backend
    quantization = os.environ.get("NEMOTRON_QUANTIZATION", "").strip()
    if quantization:
        llm_kwargs["quantization"] = quantization
    kv_cache_dtype = os.environ.get("NEMOTRON_KV_CACHE_DTYPE", "").strip()
    if kv_cache_dtype and kv_cache_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = kv_cache_dtype
    mamba_dtype = os.environ.get("NEMOTRON_MAMBA_SSM_CACHE_DTYPE", "").strip()
    if mamba_dtype:
        llm_kwargs["mamba_ssm_cache_dtype"] = mamba_dtype
    if _env_bool("NEMOTRON_ENABLE_PREFIX_CACHING", False):
        llm_kwargs["enable_prefix_caching"] = True

    _GENERATOR = LLM(**llm_kwargs)

    decoder_dtype_name = os.environ.get("NEMOTRON_DECODER_DTYPE", "bfloat16").strip().lower()
    decoder_dtype = torch.float16 if decoder_dtype_name == "float16" else torch.bfloat16
    _DECODER = AutoModel.from_pretrained(
        str(DECODER_DIR),
        trust_remote_code=True,
        dtype=decoder_dtype,
    ).to("cuda:0").eval()

    if _env_bool("NEMOTRON_DECODER_COMPILE", False):
        mode = os.environ.get("NEMOTRON_DECODER_COMPILE_MODE", "reduce-overhead")
        _DECODER.decoder = torch.compile(_DECODER.decoder, mode=mode)

    with _STATE_LOCK:
        _READY = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_models()
    yield


app = FastAPI(title="Nemotron-Labs-Image-30B-A3B", lifespan=lifespan)


@app.get("/health")
@app.get("/ready")
def health() -> JSONResponse:
    if not _READY:
        return JSONResponse(status_code=503, content={"status": "loading", "model": MODEL_ID})
    return JSONResponse(status_code=200, content={"status": "ok", "model": MODEL_ID})


@app.get("/v1/models")
def list_models() -> JSONResponse:
    if not _READY:
        raise HTTPException(status_code=503, detail="Model is still loading")
    return JSONResponse(
        status_code=200,
        content={
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "nvidia",
                }
            ],
        },
    )


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    with _STATE_LOCK:
        reqs = _REQUESTS_TOTAL
        work = _WORK_TOTAL
    body = (
        "# TYPE aipod:requests_total counter\n"
        f"aipod:requests_total {reqs}\n"
        "# TYPE aipod:work_total counter\n"
        f"aipod:work_total {work}\n"
    )
    return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4")


def _parse_size(raw: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", raw or "1024x1024")
    if not m:
        raise HTTPException(status_code=400, detail="Invalid size format; expected WIDTHxHEIGHT")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64 or w > 2048 or h > 2048 or (w % PATCH_SIZE != 0) or (h % PATCH_SIZE != 0):
        raise HTTPException(status_code=400, detail="Width and height must be multiples of 16 between 64 and 2048")
    if (w // PATCH_SIZE) * (h // PATCH_SIZE) > 4096 + 256:
        raise HTTPException(status_code=400, detail="Requested resolution exceeds visual token budget")
    return w, h


@app.post("/v1/images/generations")
async def generate_image(request: Request) -> JSONResponse:
    global _REQUESTS_TOTAL, _WORK_TOTAL
    if not _READY:
        raise HTTPException(status_code=503, detail="Model is not ready")

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must be a non-empty string")
    if len(prompt.encode("utf-8")) > 65536:
        raise HTTPException(status_code=400, detail="prompt exceeds 65536 UTF-8 bytes")

    n = payload.get("n", 1)
    if n != 1:
        raise HTTPException(status_code=400, detail="Only n=1 is supported")

    response_format = payload.get("response_format", "b64_json")
    if response_format != "b64_json":
        raise HTTPException(status_code=400, detail="Only response_format='b64_json' is supported")

    width, height = _parse_size(str(payload.get("size", "1024x1024")))
    seed = int(payload.get("seed", 42))
    temperature = float(payload.get("temperature", 0.9))
    top_p = float(payload.get("top_p", 1.0))
    top_k = int(payload.get("top_k", -1))
    grid_tokens = (height // PATCH_SIZE) * (width // PATCH_SIZE) + (height // PATCH_SIZE) + 128
    max_tokens = int(payload.get("max_tokens", max(4352, grid_tokens)))

    if not _INFER_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Another generation request is currently running")

    try:
        t0 = time.perf_counter()
        _nvtx_push("tokenize_prompt")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Generate a {width}x{height} image.\n\n{prompt}"},
        ]
        prompt_token_ids = _TOKENIZER.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors=None,
        )
        _nvtx_pop()

        t_gen_start = time.perf_counter()
        _nvtx_push("vllm_generate")
        sampling = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            seed=seed,
            n=1,
            skip_special_tokens=False,
            detokenize=False,
            stop_token_ids=[_IMAGE_END_ID],
        )
        result = _GENERATOR.generate(
            [{"prompt_token_ids": prompt_token_ids}],
            sampling,
            use_tqdm=False,
        )[0]
        generated_token_ids = list(result.outputs[0].token_ids)
        _nvtx_pop()
        t_gen_end = time.perf_counter()

        _nvtx_push("extract_codes")
        codes, grid_size = extract_l24sq_codes(generated_token_ids, width, height)
        _nvtx_pop()

        t_dec_start = time.perf_counter()
        _nvtx_push("l24sq_decode")
        indices = torch.tensor(codes, dtype=torch.long, device="cuda:0")
        sdpa_ctx = (
            torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.CUDNN_ATTENTION])
            if _env_bool("NEMOTRON_CUDNN_SDPA", False)
            else torch.inference_mode()
        )
        with torch.inference_mode(), sdpa_ctx:
            if _env_bool("NEMOTRON_DECODER_COMPILE", False):
                torch.compiler.cudagraph_mark_step_begin()
            if hasattr(_DECODER, "pack_decode") and os.environ.get("NEMOTRON_DECODER_MODE", "batch") == "pack":
                decoded = _DECODER.pack_decode(indices_list=[indices], grid_sizes=[grid_size])[0]
            else:
                decoded = _DECODER.batch_decode(indices=indices.unsqueeze(0), padded_grid_size=grid_size, grid_sizes=[grid_size])[0]
        _nvtx_pop()

        _nvtx_push("postprocess_png")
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
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
        _nvtx_pop()
        t_end = time.perf_counter()

        with _STATE_LOCK:
            _REQUESTS_TOTAL += 1
            _WORK_TOTAL += 1

        return JSONResponse(
            status_code=200,
            content={
                "created": int(time.time()),
                "data": [{"b64_json": b64_png}],
                "timings": {
                    "total_ms": round((t_end - t0) * 1000.0, 2),
                    "generate_ms": round((t_gen_end - t_gen_start) * 1000.0, 2),
                    "decode_and_encode_ms": round((t_end - t_dec_start) * 1000.0, 2),
                    "generated_tokens": len(generated_token_ids),
                    "prompt_tokens": len(prompt_token_ids),
                },
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
    finally:
        _INFER_LOCK.release()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
