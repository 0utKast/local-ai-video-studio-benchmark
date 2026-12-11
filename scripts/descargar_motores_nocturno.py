#!/usr/bin/env python3
"""Descarga idempotente de pesos MiniMax H3 + HunyuanVideo 1.5 (720p + 1080p SR) en C:."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STAGING_DIR = MODELS_DIR / ".hf_staging_nocturno"


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    repo_filename: str
    target_subdir: str
    target_name: str
    min_size_mb: float
    group: str

    @property
    def dest_path(self) -> Path:
        return MODELS_DIR / self.target_subdir / self.target_name


NOCTURNO_MODELS: list[ModelSpec] = [
    # MiniMax H3 (37.32 GB)
    ModelSpec(
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        target_subdir="diffusion_models",
        target_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        min_size_mb=18500.0,
        group="minimax_h3",
    ),
    ModelSpec(
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        target_subdir="text_encoders",
        target_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        min_size_mb=13500.0,
        group="minimax_h3",
    ),
    ModelSpec(
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="vae/minimax_h3_video_vae_int8_convrot.safetensors",
        target_subdir="vae",
        target_name="minimax_h3_video_vae_int8_convrot.safetensors",
        min_size_mb=2400.0,
        group="minimax_h3",
    ),
    ModelSpec(
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="vae/minimax_h3_audio_vae_fp32.safetensors",
        target_subdir="vae",
        target_name="minimax_h3_audio_vae_fp32.safetensors",
        min_size_mb=500.0,
        group="minimax_h3",
    ),
    # HunyuanVideo 1.5 (720p I2V + 1080p SR, 43.52 GB)
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/diffusion_models/hunyuanvideo1.5_720p_i2v_fp16.safetensors",
        target_subdir="diffusion_models",
        target_name="hunyuanvideo1.5_720p_i2v_fp16.safetensors",
        min_size_mb=14500.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/diffusion_models/hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors",
        target_subdir="diffusion_models",
        target_name="hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors",
        min_size_mb=14500.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/latent_upscale_models/hunyuanvideo15_latent_upsampler_1080p.safetensors",
        target_subdir="latent_upscale_models",
        target_name="hunyuanvideo15_latent_upsampler_1080p.safetensors",
        min_size_mb=160.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        target_subdir="text_encoders",
        target_name="qwen_2.5_vl_7b_fp8_scaled.safetensors",
        min_size_mb=8200.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
        target_subdir="text_encoders",
        target_name="byt5_small_glyphxl_fp16.safetensors",
        min_size_mb=350.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/sigclip_vision_384",
        repo_filename="sigclip_vision_patch14_384.safetensors",
        target_subdir="clip_vision",
        target_name="sigclip_vision_patch14_384.safetensors",
        min_size_mb=700.0,
        group="hunyuan15",
    ),
    ModelSpec(
        repo_id="Comfy-Org/HunyuanVideo_1.5_repackaged",
        repo_filename="split_files/vae/hunyuanvideo15_vae_fp16.safetensors",
        target_subdir="vae",
        target_name="hunyuanvideo15_vae_fp16.safetensors",
        min_size_mb=2100.0,
        group="hunyuan15",
    ),
]


def validate_model_file(path: Path, min_size_mb: float) -> tuple[bool, str]:
    if not path.is_file():
        return False, "No existe en disco"
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb < min_size_mb:
        return False, f"Tamano insuficiente ({size_mb:.1f} MB < {min_size_mb:.1f} MB)"
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors import safe_open  # type: ignore

            with safe_open(str(path), framework="pt", device="cpu") as f:
                n_keys = len(f.keys())
            if n_keys <= 0:
                return False, "Cabecera safetensors sin tensores"
            return True, f"{size_mb / 1024:.2f} GB ({n_keys} tensores)"
        except Exception as exc:  # noqa: BLE001
            return False, f"Error safetensors: {exc!r}"
    return True, f"{size_mb:.1f} MB"


def cleanup_staging() -> None:
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
        print(f"[INFO] Staging limpiado: {STAGING_DIR}")


def ensure_free_space(min_free_gb: float = 100.0) -> None:
    usage = shutil.disk_usage(MODELS_DIR)
    free_gb = usage.free / (1024**3)
    print(f"[INFO] Espacio libre en {MODELS_DIR.drive}\\: {free_gb:.2f} GB")
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Espacio insuficiente en {MODELS_DIR.drive}\\: {free_gb:.2f} GB < {min_free_gb:.2f} GB requeridos."
        )


def download_all(specs: list[ModelSpec]) -> int:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    from huggingface_hub import hf_hub_download  # type: ignore

    pending: list[ModelSpec] = []
    for spec in specs:
        ok, detail = validate_model_file(spec.dest_path, spec.min_size_mb)
        if ok:
            print(f"[SKIP] {spec.target_subdir}/{spec.target_name} -> {detail}")
        else:
            pending.append(spec)

    if not pending:
        print("[OK] Todos los modelos solicitados ya estan descargados y verificados.")
        cleanup_staging()
        return 0

    needed_gb = sum(s.min_size_mb for s in pending) / 1024.0
    ensure_free_space(max(25.0, needed_gb * 1.15))

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(pending, start=1):
        spec.dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"\n[{idx}/{len(pending)}] ({spec.group}) Descargando {spec.repo_id}/{spec.repo_filename} "
            f"-> {spec.target_subdir}/{spec.target_name}"
        )
        t0 = time.perf_counter()
        downloaded = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.repo_filename,
                local_dir=str(STAGING_DIR),
            )
        )
        shutil.move(str(downloaded), str(spec.dest_path))
        ok, detail = validate_model_file(spec.dest_path, spec.min_size_mb)
        dt = time.perf_counter() - t0
        if not ok:
            print(f"[FAIL] Verificacion post-descarga de {spec.dest_path}: {detail}")
            return 1
        print(f"[OK] {spec.target_subdir}/{spec.target_name} ({detail}) en {dt:.1f}s")

    cleanup_staging()
    usage = shutil.disk_usage(MODELS_DIR)
    print(f"\n[DONE] Descarga nocturna completa. Espacio libre restante en {MODELS_DIR.drive}\\: {usage.free / (1024**3):.2f} GB")
    return 0


def fetch_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_live_comfyui(specs: list[ModelSpec], base_url: str) -> bool:
    base = base_url.rstrip("/")
    all_ok = True
    by_folder: dict[str, list[str]] = {}
    for spec in specs:
        by_folder.setdefault(spec.target_subdir, []).append(spec.target_name)

    for folder, expected_names in sorted(by_folder.items()):
        try:
            listed = fetch_json(f"{base}/models/{folder}")
            listed_set = set(listed) if isinstance(listed, list) else set()
            for name in expected_names:
                present = name in listed_set or any(item.replace("\\", "/").endswith(name) for item in listed_set)
                print(f"[{'OK' if present else 'FAIL'}] Live /models/{folder}: {name}")
                all_ok &= present
        except urllib.error.URLError as exc:
            print(f"[FAIL] Live /models/{folder}: {exc}")
            return False
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] Live /models/{folder}: {exc!r}")
            all_ok = False
    return all_ok


def check_only(specs: list[ModelSpec], live: bool, url: str) -> int:
    all_ok = True
    total_bytes = 0
    for spec in specs:
        ok, detail = validate_model_file(spec.dest_path, spec.min_size_mb)
        print(f"[{'OK' if ok else 'FAIL'}] Disco {spec.target_subdir}/{spec.target_name}: {detail}")
        all_ok &= ok
        if spec.dest_path.is_file():
            total_bytes += spec.dest_path.stat().st_size

    staging_exists = STAGING_DIR.exists()
    print(f"[{'OK' if not staging_exists else 'WARN'}] Staging limpio ({STAGING_DIR}): {not staging_exists}")
    usage = shutil.disk_usage(MODELS_DIR)
    print(
        f"[INFO] Total modelos verificados: {total_bytes / (1024**3):.2f} GB | Libre en {MODELS_DIR.drive}\\: {usage.free / (1024**3):.2f} GB"
    )

    if live:
        all_ok &= check_live_comfyui(specs, url)
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Descarga nocturna MiniMax H3 + HunyuanVideo 1.5 en C:.")
    parser.add_argument("--check-only", action="store_true", help="Solo verifica archivos en disco sin descargar.")
    parser.add_argument("--live", action="store_true", help="Verifica deteccion en ComfyUI activo.")
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="URL base de ComfyUI.")
    args = parser.parse_args()

    if args.check_only:
        return check_only(NOCTURNO_MODELS, live=args.live, url=args.url)

    rc = download_all(NOCTURNO_MODELS)
    if rc != 0:
        return rc
    if args.live:
        return 0 if check_live_comfyui(NOCTURNO_MODELS, args.url) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
