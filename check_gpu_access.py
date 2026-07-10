#!/usr/bin/env python3
"""Check whether P2 can use CUDA from the current execution namespace."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any


NVIDIA_DEVICES = (
    "/dev/nvidia0",
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
)


def _run_nvidia_smi() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except FileNotFoundError:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"available": False, "returncode": None, "stdout": "", "stderr": "nvidia-smi timed out"}
    return {
        "available": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _torch_report() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - only for broken environments.
        return {"import_ok": False, "error": repr(exc)}
    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count())
    devices = []
    if cuda_available:
        for idx in range(device_count):
            devices.append(torch.cuda.get_device_name(idx))
    return {
        "import_ok": True,
        "version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
    }


def classify_gpu_access(torch_info: dict[str, Any], smi: dict[str, Any], devices: dict[str, bool]) -> str:
    """Classify the current CUDA state into an actionable diagnosis."""
    if not torch_info.get("import_ok"):
        return "torch_import_failed"
    if torch_info.get("cuda_available"):
        return "cuda_ready"
    if not torch_info.get("cuda_build"):
        return "cpu_only_torch"
    if smi.get("available") and not all(devices.values()):
        return "sandbox_device_nodes_hidden"
    if smi.get("available"):
        return "torch_cuda_unavailable"
    if not all(devices.values()):
        return "driver_or_device_nodes_unavailable"
    return "driver_unavailable"


def gpu_report() -> dict[str, Any]:
    torch_info = _torch_report()
    smi = _run_nvidia_smi()
    devices = {path: Path(path).exists() for path in NVIDIA_DEVICES}
    diagnosis = classify_gpu_access(torch_info, smi, devices)
    return {
        "status": "pass" if diagnosis == "cuda_ready" else "fail",
        "diagnosis": diagnosis,
        "torch": torch_info,
        "nvidia_smi": smi,
        "device_nodes": devices,
        "environment": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        },
        "message": guidance_message(diagnosis),
    }


def guidance_message(diagnosis: str) -> str:
    if diagnosis == "cuda_ready":
        return "CUDA is visible to PyTorch in this execution namespace."
    if diagnosis == "sandbox_device_nodes_hidden":
        return (
            "NVIDIA driver is visible outside the normal sandbox, but /dev/nvidia* "
            "nodes are hidden here. Rerun the P2 command with escalated/GPU-visible "
            "execution; do not start the full evidence gate on CPU."
        )
    if diagnosis == "cpu_only_torch":
        return "This Python environment has a CPU-only PyTorch build."
    if diagnosis == "driver_or_device_nodes_unavailable":
        return "NVIDIA devices are not visible. Check driver/session GPU device-node setup."
    if diagnosis == "torch_import_failed":
        return "PyTorch could not be imported from the selected Python environment."
    return "CUDA is not available to PyTorch in this execution namespace."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="Exit non-zero when CUDA is not ready.")
    parser.add_argument("--json-out", default=None, help="Optional path to write the full JSON report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = gpu_report()
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.require_cuda and report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
