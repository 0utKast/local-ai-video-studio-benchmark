#!/usr/bin/env python3
"""Escalador anime 4K UHD (3840x2160) mediante spandrel (con tiling) + FFmpeg NVENC."""

from __future__ import annotations

import argparse
import gc
import math
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import spandrel
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT_DIR / "models" / "upscale_models" / "4x-AnimeSharp.pth"


def probe_fps(video_path: Path, fallback_fps: float) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "default=nw=1:nk=1",
                str(video_path),
            ],
            text=True,
        ).strip()
        if "/" in out:
            num, den = out.split("/", 1)
            val = float(num) / float(den)
            if val > 0:
                return val
        elif out:
            val = float(out)
            if val > 0:
                return val
    except Exception:  # noqa: BLE001
        pass
    return fallback_fps if fallback_fps > 0 else 16.0


def has_audio_stream(video_path: Path) -> bool:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "default=nw=1:nk=1",
                str(video_path),
            ],
            text=True,
        ).strip()
        return bool(out)
    except Exception:  # noqa: BLE001
        return False


def upscale_tiled(
    model_desc: spandrel.ImageModelDescriptor,
    tensor: torch.Tensor,
    tile_size: int = 512,
    overlap: int = 32,
) -> torch.Tensor:
    """Ejecuta inferencia spandrel con tiling para evitar picos de VRAM/WDDM en 768p/1080p."""
    b, c, h, w = tensor.shape
    scale = int(getattr(model_desc, "scale", 4) or 4)

    if h <= tile_size and w <= tile_size:
        return model_desc(tensor).clamp_(0.0, 1.0)

    out = torch.zeros((b, c, h * scale, w * scale), dtype=torch.float32, device="cpu")
    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size

            in_x0 = max(ofs_x - overlap, 0)
            in_x1 = min(ofs_x + tile_size + overlap, w)
            in_y0 = max(ofs_y - overlap, 0)
            in_y1 = min(ofs_y + tile_size + overlap, h)

            tile = tensor[:, :, in_y0:in_y1, in_x0:in_x1]
            up_tile = model_desc(tile).clamp_(0.0, 1.0).float().cpu()

            out_x0 = ofs_x * scale
            out_x1 = min((ofs_x + tile_size), w) * scale
            out_y0 = ofs_y * scale
            out_y1 = min((ofs_y + tile_size), h) * scale

            crop_x0 = (ofs_x - in_x0) * scale
            crop_x1 = crop_x0 + (out_x1 - out_x0)
            crop_y0 = (ofs_y - in_y0) * scale
            crop_y1 = crop_y0 + (out_y1 - out_y0)

            out[:, :, out_y0:out_y1, out_x0:out_x1] = up_tile[:, :, crop_y0:crop_y1, crop_x0:crop_x1]

    return out


def upscale_video(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    audio_path: Path | None,
    keep_embedded_audio: bool,
    target_w: int,
    target_h: int,
    target_fps: int,
    cq: int,
    tile_size: int = 512,
    overlap: int = 32,
) -> None:
    if not input_path.is_file():
        raise FileNotFoundError(f"Video de entrada no encontrado: {input_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Modelo upscaler no encontrado: {model_path}")
    if audio_path is not None and not audio_path.is_file():
        raise FileNotFoundError(f"Audio no encontrado: {audio_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir video con OpenCV: {input_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
    src_fps = probe_fps(input_path, cv_fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    use_tiling = (src_w * src_h) > 450_000

    print(
        f"[INFO] Escalando {input_path.name}: {src_w}x{src_h} @ {src_fps:.3f} fps ({total_frames} frames) "
        f"-> {target_w}x{target_h} @ {target_fps} fps (tiling={'ON' if use_tiling else 'OFF'})"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_half = device.type == "cuda"

    model_desc = spandrel.ModelLoader(device=device).load_from_file(str(model_path))
    model_desc.eval()
    if use_half:
        model_desc.model.half()

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{src_fps:.6f}",
        "-i",
        "-",
    ]
    audio_source = audio_path
    if audio_source is None and keep_embedded_audio and has_audio_stream(input_path):
        audio_source = input_path

    if audio_source is not None:
        ffmpeg_cmd.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0"])
    else:
        ffmpeg_cmd.extend(["-map", "0:v:0"])

    ffmpeg_cmd.extend(
        [
            "-vf",
            f"fps={target_fps}",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p6",
            "-cq",
            str(cq),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
    )
    if audio_source is not None:
        ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

    ffmpeg_cmd.append(str(output_path))

    # Usar archivo temporal para stderr evita cualquier deadlock de pipe en Windows
    with tempfile.NamedTemporaryFile(
        mode="w+b", prefix="ffmpeg_up_", suffix=".log", delete=False
    ) as log_tmp:
        log_path = Path(log_tmp.name)

    t0 = time.perf_counter()
    processed = 0
    proc: subprocess.Popen[bytes] | None = None
    try:
        with log_path.open("wb") as err_f:
            proc = subprocess.Popen(
                ffmpeg_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=err_f,
            )
            assert proc.stdin is not None

            with torch.inference_mode():
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    tensor = (
                        torch.from_numpy(frame_rgb)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(device=device, dtype=torch.float16 if use_half else torch.float32)
                        / 255.0
                    )
                    if use_tiling:
                        up = upscale_tiled(model_desc, tensor, tile_size=tile_size, overlap=overlap)
                    else:
                        up = model_desc(tensor).clamp_(0.0, 1.0).float().cpu()

                    up_np = (
                        (up.squeeze(0).permute(1, 2, 0).numpy() * 255.0)
                        .round()
                        .astype(np.uint8)
                    )
                    if up_np.shape[1] != target_w or up_np.shape[0] != target_h:
                        up_np = cv2.resize(up_np, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    proc.stdin.write(up_np.tobytes())
                    processed += 1
                    if processed % 25 == 0:
                        print(f"  [UPSCALE] {processed}/{total_frames or '?'} frames ({time.perf_counter() - t0:.1f}s)")

            proc.stdin.close()
            rc = proc.wait()

        if rc != 0:
            err_txt = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg fallo (exit={rc}):\n{err_txt}")
    finally:
        cap.release()
        if proc is not None and proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        log_path.unlink(missing_ok=True)

    del model_desc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] {output_path} ({processed} frames en {dt:.1f}s, {size_mb:.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Escala clip de video anime a 4K UHD con NVENC.")
    parser.add_argument("--input", required=True, type=Path, help="Video MP4 de entrada.")
    parser.add_argument("--output", required=True, type=Path, help="Video 4K MP4 de salida.")
    parser.add_argument("--audio", type=Path, default=None, help="Pista de audio opcional para muxar.")
    parser.add_argument(
        "--keep-embedded-audio",
        action="store_true",
        help="Conserva la pista de audio embebida del video de entrada si no se pasa --audio.",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Modelo upscaler (.pth/.safetensors).")
    parser.add_argument("--width", type=int, default=3840, help="Ancho final.")
    parser.add_argument("--height", type=int, default=2160, help="Alto final.")
    parser.add_argument("--fps", type=int, default=24, help="FPS de salida (preservando duracion).")
    parser.add_argument("--cq", type=int, default=18, help="Calidad constante NVENC.")
    parser.add_argument("--tile-size", type=int, default=512, help="Tamano de tile para GPU.")
    parser.add_argument("--tile-overlap", type=int, default=32, help="Solape de tile.")
    args = parser.parse_args()

    upscale_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        audio_path=args.audio,
        keep_embedded_audio=args.keep_embedded_audio,
        target_w=args.width,
        target_h=args.height,
        target_fps=args.fps,
        cq=args.cq,
        tile_size=args.tile_size,
        overlap=args.tile_overlap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
