#!/usr/bin/env python3
"""Descargador idempotente y verificador de pesos Fase 2 (Wan 2.2 S2V + I2V + Encoders + Upscalers)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
STAGING_DIR = MODELS_DIR / ".hf_staging"


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    repo_filename: str
    target_subdir: str
    target_name: str
    min_size_mb: float
    group: str = "wan22"

    @property
    def dest_path(self) -> Path:
        return MODELS_DIR / self.target_subdir / self.target_name


CORE_MODELS: list[ModelSpec] = [
    # 1. Encoders y VAE compartidos (Wan 2.2 14B usa wan_2.1_vae)
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        repo_filename="split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        target_subdir="text_encoders",
        target_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        min_size_mb=5800.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors",
        target_subdir="audio_encoders",
        target_name="wav2vec2_large_english_fp16.safetensors",
        min_size_mb=500.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/vae/wan_2.1_vae.safetensors",
        target_subdir="vae",
        target_name="wan_2.1_vae.safetensors",
        min_size_mb=200.0,
    ),
    # 2. Dialogo con sincronia labial (Wan 2.2 S2V 14B FP8)
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors",
        target_subdir="diffusion_models",
        target_name="wan2.2_s2v_14B_fp8_scaled.safetensors",
        min_size_mb=14000.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
        target_subdir="loras",
        target_name="wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
        min_size_mb=1000.0,
    ),
    # 3. Planos I2V y First -> Last Frame (Wan 2.2 I2V 14B FP8)
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        target_subdir="diffusion_models",
        target_name="wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        min_size_mb=12500.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        target_subdir="diffusion_models",
        target_name="wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        min_size_mb=12500.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        target_subdir="loras",
        target_name="wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
        min_size_mb=1000.0,
    ),
    ModelSpec(
        repo_id="Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        repo_filename="split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        target_subdir="loras",
        target_name="wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        min_size_mb=1000.0,
    ),
    # 4. Upscalers Anime para masters 4K UHD
    ModelSpec(
        repo_id="utnah/esrgan",
        repo_filename="4x-AnimeSharp.pth",
        target_subdir="upscale_models",
        target_name="4x-AnimeSharp.pth",
        min_size_mb=55.0,
    ),
    ModelSpec(
        repo_id="Kim2091/2x-AnimeSharpV4",
        repo_filename="2x-AnimeSharpV4_RCAN.safetensors",
        target_subdir="upscale_models",
        target_name="2x-AnimeSharpV4_RCAN.safetensors",
        min_size_mb=25.0,
    ),
]

LTX_OPTIONAL_MODELS: list[ModelSpec] = [
    ModelSpec(
        repo_id="Lightricks/LTX-2.3-fp8",
        repo_filename="ltx-2.3-22b-distilled-fp8.safetensors",
        target_subdir="checkpoints",
        target_name="ltx-2.3-22b-distilled-fp8.safetensors",
        min_size_mb=20000.0,
        group="ltx2",
    ),
    ModelSpec(
        repo_id="Comfy-Org/ltx-2",
        repo_filename="split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors",
        target_subdir="text_encoders",
        target_name="gemma_3_12B_it_fp4_mixed.safetensors",
        min_size_mb=6000.0,
        group="ltx2",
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


def ensure_free_space(min_free_gb: float = 70.0) -> None:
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
    ensure_free_space(max(15.0, needed_gb * 1.2))

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(pending, start=1):
        spec.dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"\n[{idx}/{len(pending)}] Descargando {spec.repo_id}/{spec.repo_filename} -> {spec.target_subdir}/{spec.target_name}"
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
    print(f"\n[DONE] Descarga completa. Espacio libre restante en {MODELS_DIR.drive}\\: {usage.free / (1024**3):.2f} GB")
    return 0


def cleanup_staging() -> None:
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
        print(f"[INFO] Staging limpiado: {STAGING_DIR}")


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

    try:
        available_folders = fetch_json(f"{base}/models")
        print(f"[INFO] Carpetas de modelos expuestas por ComfyUI /models: {available_folders}")
    except urllib.error.URLError as exc:
        print(f"[FAIL] ComfyUI no accesible en {base}: {exc}")
        return False

    for folder, expected_names in sorted(by_folder.items()):
        try:
            listed = fetch_json(f"{base}/models/{folder}")
            listed_set = set(listed) if isinstance(listed, list) else set()
            for name in expected_names:
                present = name in listed_set or any(item.replace("\\", "/").endswith(name) for item in listed_set)
                print(f"[{'OK' if present else 'FAIL'}] Live /models/{folder}: {name}")
                all_ok &= present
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
    parser = argparse.ArgumentParser(description="Descarga y verifica pesos cuantizados Fase 2 en C:.")
    parser.add_argument("--include-ltx", action="store_true", help="Incluye pesos opcionales de LTX-2.3 FP8.")
    parser.add_argument("--check-only", action="store_true", help="Solo verifica archivos existentes sin descargar.")
    parser.add_argument("--live", action="store_true", help="Consulta tambien /models/<carpeta> en ComfyUI activo.")
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="URL base de ComfyUI.")
    args = parser.parse_args()

    specs = list(CORE_MODELS)
    if args.include_ltx:
        specs.extend(LTX_OPTIONAL_MODELS)

    if args.check_only:
        return check_only(specs, live=args.live, url=args.url)

    rc = download_all(specs)
    if rc != 0:
        return rc
    if args.live:
        return 0 if check_live_comfyui(specs, args.url) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
