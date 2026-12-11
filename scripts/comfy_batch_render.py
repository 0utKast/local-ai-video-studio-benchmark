#!/usr/bin/env python3
"""Cliente API unificado por lotes (Fase 4) para ComfyUI + escalado 4K UHD anime."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = ROOT_DIR / "workflows"
MODELS_DIR = ROOT_DIR / "models"
COMFY_INPUT = ROOT_DIR / "ComfyUI" / "input"
COMFY_OUTPUT = ROOT_DIR / "ComfyUI" / "output"
UPSCALER_SCRIPT = ROOT_DIR / "scripts" / "escalar_4k_anime.py"

WORKFLOW_SPECS = {
    "s2v_hq": {
        "file": "wan22_s2v_14b_hq_api.json",
        "save_node": "19",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": False,
        "engine_group": "wan22_s2v",
    },
    "s2v_fast": {
        "file": "wan22_s2v_14b_api.json",
        "save_node": "19",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": False,
        "engine_group": "wan22_s2v",
    },
    "i2v_hq": {
        "file": "wan22_i2v_14b_hq_api.json",
        "save_node": "17",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": False,
        "engine_group": "wan22_i2v",
    },
    "i2v_fast": {
        "file": "wan22_i2v_14b_api.json",
        "save_node": "17",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": False,
        "engine_group": "wan22_i2v",
    },
    "flf2v_fast": {
        "file": "wan22_flf2v_14b_api.json",
        "save_node": "18",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": False,
        "engine_group": "wan22_i2v",
    },
    "minimax_h3": {
        "file": "minimax_h3_i2v_hq_api.json",
        "save_node": "15",
        "upscale_model": MODELS_DIR / "upscale_models" / "4x-AnimeSharp.pth",
        "keep_embedded_audio": True,
        "engine_group": "minimax_h3",
    },
    "hunyuan15": {
        "file": "hunyuan15_i2v_1080p_sr_api.json",
        "save_node": "33",
        "upscale_model": MODELS_DIR / "upscale_models" / "2x-AnimeSharpV4_RCAN.safetensors",
        "keep_embedded_audio": False,
        "engine_group": "hunyuan15",
    },
}


def http_json(method: str, url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def free_comfyui_memory(base_url: str) -> None:
    print("[INFO] Liberando VRAM/RAM en ComfyUI (/free)...")
    try:
        http_json("POST", f"{base_url.rstrip('/')}/free", {"unload_models": True, "free_memory": True})
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] /free fallo: {exc}")
    time.sleep(3.0)


def query_vram_mib() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used_s, total_s = out.splitlines()[0].split(",")
        return {"used_mib": int(used_s.strip()), "total_mib": int(total_s.strip())}
    except Exception:  # noqa: BLE001
        return None


def probe_media(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


def stage_image(src: Path, prefix: str) -> str:
    if not src.is_file():
        raise FileNotFoundError(f"Imagen no encontrada: {src}")
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)
    dst_name = f"batch_{prefix}_{src.name}"
    shutil.copy2(src, COMFY_INPUT / dst_name)
    return dst_name


def stage_audio_wav(src: Path, prefix: str) -> Path:
    if not src.is_file():
        raise FileNotFoundError(f"Audio no encontrado: {src}")
    COMFY_INPUT.mkdir(parents=True, exist_ok=True)
    dst = COMFY_INPUT / f"batch_{prefix}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-nostats", "-loglevel", "error", "-i", str(src), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dst


def configure_workflow(job: dict, prefix: str) -> tuple[dict, Path | None]:
    wf_key = job["workflow"]
    spec = WORKFLOW_SPECS[wf_key]
    wf = copy.deepcopy(json.loads((WORKFLOWS_DIR / spec["file"]).read_text(encoding="utf-8")))

    img_name = stage_image(Path(job["image"]), f"{prefix}_img")
    prompt_txt = job["prompt"]
    seed = int(job.get("seed", 42001))
    length = job.get("length")
    staged_audio: Path | None = None

    if wf_key in ("s2v_hq", "s2v_fast"):
        if not job.get("audio"):
            raise ValueError(f"El workflow {wf_key} requiere 'audio'")
        staged_audio = stage_audio_wav(Path(job["audio"]), f"{prefix}_aud")
        wf["7"]["inputs"]["image"] = img_name
        wf["8"]["inputs"]["audio"] = staged_audio.name
        wf["10"]["inputs"]["text"] = prompt_txt
        if length is not None:
            wf["12"]["inputs"]["length"] = int(length)
        wf["13"]["inputs"]["seed"] = seed
        wf["19"]["inputs"]["filename_prefix"] = prefix
    elif wf_key in ("i2v_hq", "i2v_fast"):
        wf["9"]["inputs"]["image"] = img_name
        wf["10"]["inputs"]["text"] = prompt_txt
        if length is not None:
            wf["12"]["inputs"]["length"] = int(length)
        wf["13"]["inputs"]["noise_seed"] = seed
        wf["17"]["inputs"]["filename_prefix"] = prefix
    elif wf_key == "flf2v_fast":
        if not job.get("end_image"):
            raise ValueError("flf2v_fast requiere 'end_image'")
        end_name = stage_image(Path(job["end_image"]), f"{prefix}_end")
        wf["9"]["inputs"]["image"] = img_name
        wf["10"]["inputs"]["image"] = end_name
        wf["11"]["inputs"]["text"] = prompt_txt
        if length is not None:
            wf["13"]["inputs"]["length"] = int(length)
        wf["14"]["inputs"]["noise_seed"] = seed
        wf["18"]["inputs"]["filename_prefix"] = prefix
    elif wf_key == "minimax_h3":
        wf["5"]["inputs"]["image"] = img_name
        wf["6"]["inputs"]["prompt"] = prompt_txt
        if length is not None:
            wf["6"]["inputs"]["length"] = int(length)
        wf["7"]["inputs"]["noise_seed"] = seed
        wf["15"]["inputs"]["filename_prefix"] = prefix
    elif wf_key == "hunyuan15":
        wf["7"]["inputs"]["image"] = img_name
        wf["9"]["inputs"]["text"] = prompt_txt
        if length is not None:
            wf["11"]["inputs"]["length"] = int(length)
        wf["12"]["inputs"]["noise_seed"] = seed
        wf["33"]["inputs"]["filename_prefix"] = prefix
    else:
        raise ValueError(f"Workflow no soportado: {wf_key}")

    return wf, staged_audio


def extract_output_file(outputs: dict, save_node_id: str) -> Path:
    node_out = outputs.get(save_node_id, {})
    for items in node_out.values():
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "filename" in item:
                    sub = item.get("subfolder", "")
                    cand = (COMFY_OUTPUT / sub / item["filename"]) if sub else (COMFY_OUTPUT / item["filename"])
                    if cand.is_file():
                        return cand
    raise RuntimeError(f"No se encontro archivo de salida en nodo {save_node_id}: {node_out}")


def submit_and_wait(base_url: str, workflow: dict, save_node_id: str, label: str) -> tuple[Path, float, dict | None]:
    base = base_url.rstrip("/")
    client_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    try:
        res = http_json("POST", f"{base}/prompt", {"prompt": workflow, "client_id": client_id})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} enviando {label}: {body}") from exc

    prompt_id = res.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"Respuesta inesperada de /prompt para {label}: {res}")
    print(f"[QUEUE] {label} -> prompt_id={prompt_id}")

    while True:
        time.sleep(5.0)
        hist = http_json("GET", f"{base}/history/{prompt_id}")
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        status_str = status.get("status_str")
        if status_str == "error":
            raise RuntimeError(f"Error en ComfyUI ejecutando {label}: {json.dumps(status, indent=2)}")
        if status.get("completed") or status_str == "success":
            dt = time.perf_counter() - t0
            vram = query_vram_mib()
            out_path = extract_output_file(entry.get("outputs", {}), save_node_id)
            print(f"[DONE] {label} en {dt:.1f}s | VRAM={vram} | salida={out_path.name}")
            return out_path, dt, vram


def create_qa_grid(video_path: Path, out_png: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir video para QA: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    fracs = [0.10, 0.35, 0.65, 0.90]
    tiles = []
    for frac in fracs:
        idx = min(max(0, int(total * frac)), max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.putText(
            frame,
            f"frame {idx}/{total} ({int(frac * 100)}%)",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )
        tiles.append(frame)
    cap.release()
    grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"[QA] Hoja de contacto generada: {out_png}")


def run_batch(
    jobs: list[dict],
    base_url: str,
    skip_existing: bool,
    summary_path: Path | None,
) -> list[dict]:
    results: list[dict] = []
    prev_group: str | None = None

    def flush_summary() -> None:
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    try:
        # Fase A: renders en ComfyUI
        for idx, job in enumerate(jobs, start=1):
            wf_key = job["workflow"]
            spec = WORKFLOW_SPECS[wf_key]
            name = job.get("name") or Path(job["out"]).stem
            out_4k = Path(job["out"])
            raw_mp4 = Path(job["raw_out"]) if job.get("raw_out") else out_4k.with_name(f"{out_4k.stem}_raw.mp4")
            qa_png = Path(job["qa_out"]) if job.get("qa_out") else out_4k.with_name(f"qa_{out_4k.stem}.png")

            entry = {
                "index": idx,
                "name": name,
                "workflow": wf_key,
                "out_4k_mp4": str(out_4k),
                "raw_mp4": str(raw_mp4),
                "qa_png": str(qa_png),
                "skip_upscale": bool(job.get("skip_upscale", False)),
                "status": "pending",
            }

            if skip_existing and out_4k.is_file() and out_4k.stat().st_size > 1_000_000:
                print(f"[SKIP] {name} ya existe ({out_4k.stat().st_size / (1024**2):.2f} MB)")
                entry["status"] = "skipped_existing"
                entry["out_4k_probe"] = probe_media(out_4k)
                results.append(entry)
                flush_summary()
                continue

            if prev_group is not None and prev_group != spec["engine_group"]:
                free_comfyui_memory(base_url)
            prev_group = spec["engine_group"]

            try:
                wf, staged_audio = configure_workflow(job, name)
                comfy_mp4, gen_s, vram = submit_and_wait(base_url, wf, spec["save_node"], name)
                raw_mp4.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(comfy_mp4, raw_mp4)
                entry.update(
                    {
                        "status": "OK" if entry["skip_upscale"] else "rendered",
                        "comfy_seconds": round(gen_s, 2),
                        "vram_after_render": vram,
                        "staged_audio": str(staged_audio) if staged_audio else None,
                        "raw_probe": probe_media(raw_mp4),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] {name} fallo en ComfyUI: {exc}")
                entry.update({"status": "error_render", "error": str(exc)})
                free_comfyui_memory(base_url)

            results.append(entry)
            flush_summary()

        # Liberar VRAM de ComfyUI antes de cualquier escalado 4K
        pending_upscale = [r for r in results if r.get("status") == "rendered"]
        if pending_upscale:
            free_comfyui_memory(base_url)

        # Fase B: escalado 4K UHD + hojas QA
        for entry in pending_upscale:
            spec = WORKFLOW_SPECS[entry["workflow"]]
            out_4k = Path(entry["out_4k_mp4"])
            raw_mp4 = Path(entry["raw_mp4"])
            qa_png = Path(entry["qa_png"])
            cmd = [
                sys.executable,
                "-u",
                str(UPSCALER_SCRIPT),
                "--input",
                str(raw_mp4),
                "--output",
                str(out_4k),
                "--model",
                str(spec["upscale_model"]),
                "--fps",
                "24",
                "--cq",
                "18",
            ]
            if entry.get("staged_audio"):
                cmd.extend(["--audio", entry["staged_audio"]])
            elif spec["keep_embedded_audio"]:
                cmd.append("--keep-embedded-audio")

            try:
                t0 = time.perf_counter()
                subprocess.run(cmd, check=True)
                up_s = time.perf_counter() - t0
                create_qa_grid(out_4k, qa_png)
                entry.update(
                    {
                        "status": "OK",
                        "upscale_4k_seconds": round(up_s, 2),
                        "out_4k_probe": probe_media(out_4k),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] {entry['name']} fallo en escalado 4K: {exc}")
                entry.update({"status": "error_upscale", "error": str(exc)})
            flush_summary()
    finally:
        free_comfyui_memory(base_url)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Cliente API batch compartido ComfyUI -> 4K UHD.")
    parser.add_argument("--manifest", type=Path, help="Ruta a manifiesto JSON de trabajos.")
    parser.add_argument("--workflow", choices=sorted(WORKFLOW_SPECS.keys()), help="Workflow individual.")
    parser.add_argument("--image", type=Path, help="Imagen inicial.")
    parser.add_argument("--end-image", type=Path, default=None, help="Imagen final (solo flf2v_fast).")
    parser.add_argument("--audio", type=Path, default=None, help="Audio de entrada (s2v_hq/s2v_fast).")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt positivo.")
    parser.add_argument("--out", type=Path, help="Ruta del MP4 4K de salida (o raw si --skip-upscale).")
    parser.add_argument("--seed", type=int, default=42001, help="Semilla.")
    parser.add_argument("--length", type=int, default=None, help="Numero de frames.")
    parser.add_argument("--skip-upscale", action="store_true", help="Omite escalado 4K.")
    parser.add_argument("--skip-existing", action="store_true", help="Omite trabajos cuyo --out ya existe (>1 MB).")
    parser.add_argument("--summary-out", type=Path, default=None, help="Ruta JSON de resumen.")
    parser.add_argument("--url", default="http://127.0.0.1:8188", help="URL de ComfyUI.")
    args = parser.parse_args()

    if args.manifest:
        raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        jobs = raw_manifest["jobs"] if isinstance(raw_manifest, dict) else raw_manifest
        summary_path = args.summary_out or args.manifest.with_name(f"resumen_{args.manifest.stem}.json")
    else:
        if not (args.workflow and args.image and args.prompt and args.out):
            parser.error("Modo individual requiere --workflow, --image, --prompt y --out (o usar --manifest).")
        jobs = [
            {
                "name": args.out.stem,
                "workflow": args.workflow,
                "image": str(args.image),
                "end_image": str(args.end_image) if args.end_image else None,
                "audio": str(args.audio) if args.audio else None,
                "prompt": args.prompt,
                "out": str(args.out),
                "seed": args.seed,
                "length": args.length,
                "skip_upscale": args.skip_upscale,
            }
        ]
        summary_path = args.summary_out

    results = run_batch(jobs, base_url=args.url, skip_existing=args.skip_existing, summary_path=summary_path)
    ok_n = sum(1 for r in results if r.get("status") in ("OK", "skipped_existing"))
    print(f"\n[BATCH COMPLETE] {ok_n}/{len(results)} trabajos OK/existentes.")
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
