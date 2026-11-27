#!/usr/bin/env python3
"""Summarize an Nsight Systems (.nsys-rep / .sqlite) trace into structured JSON."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from pathlib import Path


def run_nsys_report(sqlite_path: str, report: str) -> list[dict]:
    cmd = ["nsys", "stats", "--report", report, "--format", "csv", sqlite_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return []
    lines = [
        l for l in res.stdout.splitlines()
        if l.strip() and not l.startswith("NOTICE:") and not l.startswith("Generating") and not l.startswith("Processing [")
    ]
    if not lines:
        return []
    start_idx = 0
    for i, line in enumerate(lines):
        if "," in line and ("Time" in line or "Name" in line or "Range" in line or "Operation" in line):
            start_idx = i
            break
    reader = csv.DictReader(io.StringIO("\n".join(lines[start_idx:])))
    return list(reader)


def summarize(rep_path: str) -> dict:
    p = Path(rep_path)
    sqlite_path = str(p.with_suffix(".sqlite"))
    if not Path(sqlite_path).exists():
        subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", sqlite_path, str(p)], check=True)

    kernels = run_nsys_report(sqlite_path, "cuda_gpu_kern_sum")[:15]
    apis = run_nsys_report(sqlite_path, "cuda_api_sum")[:12]
    nvtx = run_nsys_report(sqlite_path, "nvtx_sum")[:15]
    memops = run_nsys_report(sqlite_path, "cuda_gpu_mem_time_sum")[:10]

    return {
        "trace": str(p),
        "top_kernels": kernels,
        "top_cuda_apis": apis,
        "nvtx_ranges": nvtx,
        "mem_ops": memops,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rep_path")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data = summarize(args.rep_path)
    txt = json.dumps(data, indent=2)
    if args.out:
        Path(args.out).write_text(txt)
    else:
        print(txt)


if __name__ == "__main__":
    main()
