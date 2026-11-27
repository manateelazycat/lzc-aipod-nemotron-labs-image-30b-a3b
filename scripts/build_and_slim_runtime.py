#!/usr/bin/env python3
"""Build, slim (FROM scratch), audit, and package Thor runtime archive for Nemotron-Labs-Image-30B-A3B."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import uuid
from pathlib import Path
from typing import Any


FORBIDDEN_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".pt", ".pth", ".onnx", ".ckpt")
FORBIDDEN_STATIC_SUFFIXES = (".a", ".debug", ".whl")


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def inspect_base_image(image: str) -> dict[str, Any]:
    raw = subprocess.check_output(["docker", "image", "inspect", image], text=True)
    info = json.loads(raw)[0]
    cfg = info.get("Config") or {}
    return {
        "env": cfg.get("Env") or [],
        "workdir": cfg.get("WorkingDir") or "/workspace",
        "platform": f"{info.get('Os', 'linux')}/{info.get('Architecture', 'arm64')}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-image", default="local/qwen36-35b-a3b-nvfp4-thor:0.1.1")
    ap.add_argument("--target-image", default="local/nemotron-labs-image-30b-a3b-thor:0.1.0")
    ap.add_argument("--runtime-dir", required=True)
    ap.add_argument("--out-tar-gz", required=True)
    ap.add_argument("--audit-json", required=True)
    args = ap.parse_args()

    stage = Path(f"/tmp/nemotron-slim-{uuid.uuid4().hex[:8]}")
    rootfs = stage / "rootfs"
    rootfs.mkdir(parents=True, exist_ok=True)
    try:
        meta = inspect_base_image(args.base_image)
        cid = subprocess.check_output(["docker", "create", args.base_image], text=True).strip()
        try:
            tar_proc = subprocess.Popen(["docker", "export", cid], stdout=subprocess.PIPE)
            subprocess.run(["tar", "-C", str(rootfs), "-xf", "-"], stdin=tar_proc.stdout, check=True)
            tar_proc.wait()
            if tar_proc.returncode != 0:
                raise RuntimeError("docker export failed")
        finally:
            subprocess.run(["docker", "rm", "-f", cid], check=False, stdout=subprocess.DEVNULL)

        # Copy /runtime files
        rt_dst = rootfs / "runtime"
        rt_dst.mkdir(parents=True, exist_ok=True)
        for src in Path(args.runtime_dir).iterdir():
            if src.is_file() and src.suffix in (".py", ".sh", ".json"):
                shutil.copy2(src, rt_dst / src.name)

        # Clean caches, unrelated vendor leftovers, pycache, temporary files, and verify zero model weights
        removed = []
        for pattern in (
            "root/.cache",
            "root/.triton",
            "root/.nv",
            "tmp/*",
            "var/tmp/*",
            "opt/minimax-h3",
            "workspace/vdn-h3",
            "workspace/cache",
        ):
            for p in rootfs.glob(pattern):
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
                    removed.append(str(p.relative_to(rootfs)))

        for p in rootfs.rglob("__pycache__"):
            shutil.rmtree(p, ignore_errors=True)

        # Audit final rootfs for forbidden model weights (allow Python .pth hooks & compressed_tensors hadamards.safetensors)
        leaked_weights = []
        for p in rootfs.rglob("*"):
            if not p.is_symlink() and p.is_file() and p.suffix.lower() in FORBIDDEN_WEIGHT_SUFFIXES:
                if (
                    p.suffix.lower() == ".pth"
                    and p.parent.name in ("dist-packages", "site-packages")
                    and p.stat().st_size <= 16384
                ):
                    continue
                if p.name == "hadamards.safetensors" and "compressed_tensors" in p.parts:
                    continue
                leaked_weights.append(str(p.relative_to(rootfs)))
        if leaked_weights:
            raise RuntimeError(f"Model weights found in runtime rootfs: {leaked_weights[:5]}")

        # Build single-layer FROM scratch image
        df_lines = ["FROM scratch", "COPY rootfs/ /"]
        for env_entry in meta["env"]:
            k, _, v = env_entry.partition("=")
            df_lines.append(f"ENV {k}={json.dumps(v)}")
        df_lines.append(f"WORKDIR {meta['workdir']}")
        df_lines.append('ENTRYPOINT ["python3", "/runtime/server.py"]')
        (stage / "Dockerfile").write_text("\n".join(df_lines) + "\n")

        subprocess.run(
            ["docker", "build", "--platform", meta["platform"], "-t", args.target_image, str(stage)],
            check=True,
        )

        # Export docker save -> .tar and .tar.gz
        out_gz = Path(args.out_tar_gz)
        out_gz.parent.mkdir(parents=True, exist_ok=True)
        out_tar = out_gz.with_suffix("")
        subprocess.run(["docker", "save", "-o", str(out_tar), args.target_image], check=True)
        unpacked_size = out_tar.stat().st_size
        with out_tar.open("rb") as fin, gzip.open(out_gz, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout, length=8 << 20)
        out_tar.unlink()

        gz_sha, gz_size = sha256_file(out_gz)
        inspect_out = json.loads(subprocess.check_output(["docker", "image", "inspect", args.target_image], text=True))[0]
        image_id = inspect_out["Id"]

        audit = {
            "target": "thor",
            "image": args.target_image,
            "imageId": image_id,
            "configImageId": image_id,
            "runtimeImageSha256": gz_sha,
            "archiveName": out_gz.name,
            "archiveSize": gz_size,
            "unpackedSize": unpacked_size,
            "layerCount": len(inspect_out.get("RootFS", {}).get("Layers", [])),
            "leakedWeightsCount": 0,
            "removedCaches": removed,
        }
        Path(args.audit_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit_json).write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
