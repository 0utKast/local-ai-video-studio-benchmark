#!/usr/bin/env python3
"""Verificador del entorno local de ComfyUI para RTX 5070 Ti (Blackwell sm_120)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
COMFY_DIR = ROOT_DIR / "ComfyUI"
MODELS_DIR = ROOT_DIR / "models"
EXTRA_PATHS_FILE = COMFY_DIR / "extra_model_paths.yaml"

EXPECTED_CUSTOM_NODES = [
    "ComfyUI-WanVideoWrapper",
    "ComfyUI-KJNodes",
    "ComfyUI-GGUF",
    "ComfyUI-VideoHelperSuite",
]

REQUIRED_IMPORTS = [
    "comfyui_manager",
    "gguf",
    "diffusers",
    "accelerate",
    "peft",
    "cv2",
    "av",
    "pyloudnorm",
    "color_matcher",
    "spandrel",
    "sentencepiece",
    "google.protobuf",
    "yaml",
    "aiohttp",
    "safetensors",
    "transformers",
]

LIVE_EXPECTED_NODES = {
    "ComfyUI-WanVideoWrapper": ["WanVideoModelLoader", "WanVideoSampler"],
    "ComfyUI-KJNodes": ["ImageResizeKJv2", "GetImageSizeAndCount"],
    "ComfyUI-GGUF": ["UnetLoaderGGUF", "CLIPLoaderGGUF"],
    "ComfyUI-VideoHelperSuite": ["VHS_VideoCombine", "VHS_LoadVideo"],
}


def print_check(label: str, ok: bool, detail: str) -> None:
    status = "OK" if ok else "FAIL"
    print(f"[{status}] {label}: {detail}")


def check_offline() -> int:
    all_ok = True
    if COMFY_DIR.is_dir() and str(COMFY_DIR) not in sys.path:
        sys.path.insert(0, str(COMFY_DIR))

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info[:2] == (3, 12)
    print_check("Python", py_ok, f"{py_ver} ({sys.executable})")
    all_ok &= py_ok

    try:
        import torch  # type: ignore

        torch_ver = torch.__version__
        cu_ok = "+cu130" in torch_ver or "+cu13" in torch_ver or "+cu128" in torch_ver
        print_check("PyTorch", cu_ok, torch_ver)
        all_ok &= cu_ok

        cuda_ok = torch.cuda.is_available()
        print_check("CUDA disponible", cuda_ok, str(cuda_ok))
        all_ok &= cuda_ok

        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            gpu_ok = ("5070 Ti" in name) and (cap == (12, 0)) and (vram_gb >= 15.0)
            print_check(
                "GPU Blackwell",
                gpu_ok,
                f"{name} | capability={cap} | VRAM={vram_gb:.2f} GiB",
            )
            all_ok &= gpu_ok

            for dtype_name, dtype in [("fp16", torch.float16), ("bf16", torch.bfloat16)]:
                try:
                    a = torch.randn((512, 512), device="cuda", dtype=dtype)
                    b = torch.randn((512, 512), device="cuda", dtype=dtype)
                    c = a @ b
                    torch.cuda.synchronize()
                    print_check(f"CUDA matmul {dtype_name}", True, f"shape={tuple(c.shape)}")
                except Exception as exc:  # noqa: BLE001
                    print_check(f"CUDA matmul {dtype_name}", False, repr(exc))
                    all_ok = False
    except Exception as exc:  # noqa: BLE001
        print_check("PyTorch/CUDA", False, repr(exc))
        all_ok = False

    try:
        importlib.import_module("xformers")
        print_check("Sin xformers", False, "xformers esta instalado y puede romper Blackwell")
        all_ok = False
    except ImportError:
        print_check("Sin xformers", True, "No instalado (usando PyTorch SDPA nativo)")

    for mod in REQUIRED_IMPORTS:
        try:
            loaded = importlib.import_module(mod)
            ver = getattr(loaded, "__version__", "importado")
            print_check(f"Import {mod}", True, str(ver))
        except Exception as exc:  # noqa: BLE001
            print_check(f"Import {mod}", False, repr(exc))
            all_ok = False

    if EXTRA_PATHS_FILE.exists():
        import yaml  # type: ignore

        data = yaml.safe_load(EXTRA_PATHS_FILE.read_text(encoding="utf-8")) or {}
        comfy_cfg = data.get("comfyui", {})
        base_path = Path(comfy_cfg.get("base_path", ""))
        cfg_ok = bool(comfy_cfg) and base_path.resolve() == ROOT_DIR.resolve()
        print_check("extra_model_paths.yaml", cfg_ok, f"base_path={base_path}")
        all_ok &= cfg_ok

        missing_dirs = []
        for key, val in comfy_cfg.items():
            if key in ("base_path", "is_default"):
                continue
            entries = [line.strip() for line in str(val).splitlines() if line.strip()]
            for rel in entries:
                target = base_path / rel
                if not target.is_dir():
                    missing_dirs.append(str(target))
        dirs_ok = len(missing_dirs) == 0 and MODELS_DIR.is_dir()
        print_check(
            "Carpetas models/ en C:",
            dirs_ok,
            "Todas presentes" if dirs_ok else f"Faltan: {missing_dirs}",
        )
        all_ok &= dirs_ok
    else:
        print_check("extra_model_paths.yaml", False, f"No existe {EXTRA_PATHS_FILE}")
        all_ok = False

    custom_nodes_dir = COMFY_DIR / "custom_nodes"
    for node_dir in EXPECTED_CUSTOM_NODES:
        p = custom_nodes_dir / node_dir
        exists = p.is_dir() and any(p.iterdir())
        print_check(f"Nodo {node_dir}", exists, str(p))
        all_ok &= exists

    return 0 if all_ok else 1


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_live(base_url: str) -> int:
    all_ok = True
    base = base_url.rstrip("/")

    try:
        stats = fetch_json(f"{base}/system_stats")
        devices = stats.get("devices", [])
        sys_info = stats.get("system", {})
        gpu_names = [d.get("name", "") for d in devices]
        vram_total_gb = (
            devices[0].get("vram_total", 0) / (1024**3) if devices else 0.0
        )
        gpu_ok = any("5070 Ti" in g for g in gpu_names) and vram_total_gb >= 15.0
        print_check(
            "Live /system_stats",
            gpu_ok,
            f"ComfyUI={sys_info.get('comfyui_version')} | PyTorch={sys_info.get('pytorch_version')} | GPUs={gpu_names} | VRAM={vram_total_gb:.2f} GiB",
        )
        all_ok &= gpu_ok
    except urllib.error.URLError as exc:
        print_check("Live /system_stats", False, f"No accesible en {base}: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print_check("Live /system_stats", False, repr(exc))
        return 1

    try:
        obj_info = fetch_json(f"{base}/object_info")
        for repo_name, expected_nodes in LIVE_EXPECTED_NODES.items():
            found = [n for n in expected_nodes if n in obj_info]
            ok = len(found) == len(expected_nodes)
            print_check(
                f"Live nodos {repo_name}",
                ok,
                f"Presentes={found}" if ok else f"Esperados={expected_nodes}, presentes={found}",
            )
            all_ok &= ok
    except Exception as exc:  # noqa: BLE001
        print_check("Live /object_info", False, repr(exc))
        all_ok = False

    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica instalacion local de ComfyUI.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="Verifica entorno local sin servidor.")
    group.add_argument("--live", action="store_true", help="Verifica servidor activo en HTTP.")
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="URL base de ComfyUI.")
    args = parser.parse_args()

    if args.live:
        return check_live(args.url)
    return check_offline()


if __name__ == "__main__":
    raise SystemExit(main())
