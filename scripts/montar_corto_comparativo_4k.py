#!/usr/bin/env python3
"""Ensambla los cortos comparativos de ~30 s en 4K UHD (Google Flow vs MiniMax H3 vs Wan 2.2 HQ vs HunyuanVideo 1.5)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SALIDAS_4K = ROOT_DIR / "salidas_4k"
COMP_DIR = SALIDAS_4K / "comparativa_motores"
OUT_CORTO_DIR = SALIDAS_4K / "corto_comparativo_30s"
QA_DIR = ROOT_DIR / "pruebas_piloto" / "corto_comparativo_30s"

FLOW_DIR = Path(r"C:\Users\educa\Documents\Mods_cyberpunk2077\corto_animado_proyecto_icaro\03_CLIPS_FLOW")
AUDIO_ES_DIR = Path(r"C:\Users\educa\Documents\Mods_cyberpunk2077\mods\project_icarus\files\r6\audioware\ProjectIcarus\audio\es")

DANTE_ES_OGG = AUDIO_ES_DIR / "icarus_a1_s3_dante_brief_02.ogg"
INES_ES_OGG = AUDIO_ES_DIR / "icarus_a2_s1_ines_ans_2044_2.ogg"

PLANOS = [
    {"id": "P1", "key": "S01", "dur": 5.00, "title": "P1 Night City"},
    {"id": "P2", "key": "S12", "dur": 5.00, "title": "P2 Calle Lluvia"},
    {"id": "P3", "key": "S02", "dur": 5.00, "title": "P3 Carretera"},
    {"id": "P4", "key": "S04", "dur": 4.69, "title": "P4 Dante (ES)"},
    {"id": "P5", "key": "S14", "dur": 5.05, "title": "P5 Ines (ES)"},
    {"id": "P6", "key": "S05", "dur": 5.00, "title": "P6 Moto Akira"},
]


def run_ffmpeg_safe(cmd: list[str], label: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w+b", prefix="ff_mont_", suffix=".log", delete=False) as tf:
        log_path = Path(tf.name)
    try:
        with log_path.open("wb") as err_f:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err_f, check=False)
        if proc.returncode != 0:
            err_txt = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg fallo ({label}, rc={proc.returncode}):\n{err_txt}")
    finally:
        log_path.unlink(missing_ok=True)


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


def has_audio(path: Path) -> bool:
    info = probe_media(path)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def draw_label_png(text: str, out_png: Path, width: int = 1200, height: int = 110) -> None:
    img = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.rectangle(img, (12, 12), (width - 12, height - 12), (12, 18, 32, 210), thickness=-1)
    cv2.rectangle(img, (12, 12), (width - 12, height - 12), (56, 189, 248, 255), thickness=3)
    cv2.putText(
        img,
        text,
        (36, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.55,
        (241, 245, 249, 255),
        3,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_png), img)


def normalize_segment(
    src_video: Path,
    dur: float,
    label_text: str,
    out_seg: Path,
    override_audio: Path | None,
    tmp_dir: Path,
) -> None:
    overlay_png = tmp_dir / f"lbl_{out_seg.stem}.png"
    draw_label_png(label_text, overlay_png)

    vf = (
        f"[0:v]scale=3840:2160:flags=lanczos,fps=24,tpad=stop_mode=clone:stop_duration=0.6,"
        f"trim=duration={dur:.3f},setpts=PTS-STARTPTS[base];"
        f"[base][1:v]overlay=x=48:y=42:format=auto,format=yuv420p[v]"
    )

    cmd = ["ffmpeg", "-y", "-nostats", "-loglevel", "warning", "-i", str(src_video), "-i", str(overlay_png)]

    if override_audio is not None:
        cmd.extend(["-i", str(override_audio)])
        filter_complex = (
            f"{vf};"
            f"[2:a]aresample=48000,aformat=channel_layouts=stereo,apad=pad_dur=0.6,atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[a]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]"])
    elif has_audio(src_video):
        filter_complex = (
            f"{vf};"
            f"[0:a]aresample=48000,aformat=channel_layouts=stereo,apad=pad_dur=0.6,atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[a]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[v]", "-map", "[a]"])
    else:
        cmd.extend(["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
        cmd.extend(["-filter_complex", f"{vf};[2:a]atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[a]", "-map", "[v]", "-map", "[a]"])

    cmd.extend(
        [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p6",
            "-cq",
            "18",
            "-r",
            "24",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_seg),
        ]
    )
    run_ffmpeg_safe(cmd, out_seg.name)


def build_short(
    engine_label: str,
    short_name: str,
    clip_map: dict[str, Path],
    use_dialogue_voices: bool,
    tmp_dir: Path,
    planos: list[dict] = PLANOS,
    out_dir: Path = OUT_CORTO_DIR,
) -> Path | None:
    missing = [p["id"] for p in planos if not clip_map.get(p["id"]) or not clip_map[p["id"]].is_file()]
    if missing:
        print(f"[SKIP] {short_name}: faltan planos {missing}")
        return None

    seg_dir = tmp_dir / short_name
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_paths: list[Path] = []

    for plano in planos:
        pid = plano["id"]
        src = clip_map[pid]
        ov_audio = None
        if use_dialogue_voices and pid == "P4":
            ov_audio = DANTE_ES_OGG
        elif use_dialogue_voices and pid == "P5":
            ov_audio = INES_ES_OGG

        seg_out = seg_dir / f"{pid}.mp4"
        normalize_segment(
            src_video=src,
            dur=plano["dur"],
            label_text=f"{engine_label} | {plano['title']}",
            out_seg=seg_out,
            override_audio=ov_audio,
            tmp_dir=seg_dir,
        )
        seg_paths.append(seg_out)

    concat_txt = seg_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_paths), encoding="utf-8")

    out_mp4 = out_dir / f"{short_name}.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "warning",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p6",
        "-cq",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    run_ffmpeg_safe(cmd, out_mp4.name)
    print(f"[OK] Corto ensamblado: {out_mp4}")
    return out_mp4


def build_splitscreen_2x2(quad_videos: list[tuple[str, Path]], out_mp4: Path) -> Path:
    assert len(quad_videos) == 4, "Se necesitan exactamente 4 cortos para el mosaico 2x2"
    v0, v1, v2, v3 = [p for _, p in quad_videos]
    # Audio maestro: en P1/P2/P3/P6 usamos pista de Flow (0) o MiniMax (1), y en P4/P5 usamos Wan2.2 S2V / Hibrido (o la del cuarto slot)
    # Mas limpio: usamos el audio del corto 3 (Wan 2.2 HQ o Hibrido, que lleva las voces exactas ES en P4/P5 y silencio limpio en P1-P3/P6) o mezclamos Flow/MiniMax; aqui usamos pista [2:a] (Wan2.2 HQ / Hibrido) que tiene dialogo ES sincronizado sin solapar 4 audios.
    filter_complex = (
        "[0:v]scale=1920:1080:flags=lanczos[tl];"
        "[1:v]scale=1920:1080:flags=lanczos[tr];"
        "[2:v]scale=1920:1080:flags=lanczos[bl];"
        "[3:v]scale=1920:1080:flags=lanczos[br];"
        "[tl][tr]hstack=inputs=2[top];"
        "[bl][br]hstack=inputs=2[bot];"
        "[top][bot]vstack=inputs=2,format=yuv420p[v]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "warning",
        "-i",
        str(v0),
        "-i",
        str(v1),
        "-i",
        str(v2),
        "-i",
        str(v3),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-map",
        "2:a",
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p6",
        "-cq",
        "18",
        "-r",
        "24",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    run_ffmpeg_safe(cmd, out_mp4.name)
    print(f"[OK] Split-screen 2x2 4K: {out_mp4}")
    return out_mp4


def create_6shot_qa(video_path: Path, out_png: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    mids = [2.5, 7.5, 12.5, 17.3, 22.2, 27.2]
    tiles = []
    for sec in mids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        tiles.append(frame)
    cap.release()
    grid = np.vstack(
        [
            np.hstack([tiles[0], tiles[1], tiles[2]]),
            np.hstack([tiles[3], tiles[4], tiles[5]]),
        ]
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"[QA] Mosaico 6 planos generado: {out_png}")


def create_2shot_qa(video_path: Path, out_png: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    tiles = []
    for sec in [2.5, 7.5]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        tiles.append(frame)
    cap.release()
    grid = np.vstack(tiles)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), grid)
    print(f"[QA] Mosaico S01+S12 generado: {out_png}")


def main() -> int:
    OUT_CORTO_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    maps = {
        "flow": (
            "Google Flow (Nube)",
            "corto_30s_01_Google_Flow_4k",
            False,
            {
                "P1": FLOW_DIR / "S01A.mp4",
                "P2": FLOW_DIR / "S12a.mp4",
                "P3": FLOW_DIR / "S02A.mp4",
                "P4": FLOW_DIR / "S04A.mp4",
                "P5": FLOW_DIR / "s14A.mp4",
                "P6": FLOW_DIR / "S05A.mp4",
            },
        ),
        "minimax_h3": (
            "MiniMax H3 (Local 24fps)",
            "corto_30s_02_MiniMax_H3_4k",
            False,
            {
                "P1": COMP_DIR / "minimax_h3_S01_nightcity_4k.mp4",
                "P2": COMP_DIR / "minimax_h3_S12_calle_4k.mp4",
                "P3": COMP_DIR / "minimax_h3_P3_S02_4k.mp4",
                "P4": COMP_DIR / "minimax_h3_P4_S04_4k.mp4",
                "P5": COMP_DIR / "minimax_h3_P5_S14_4k.mp4",
                "P6": COMP_DIR / "minimax_h3_P6_S05_4k.mp4",
            },
        ),
        "wan22_hq": (
            "Wan 2.2 HQ (I2V + S2V)",
            "corto_30s_03_Wan22_HQ_I2V_S2V_4k",
            True,
            {
                "P1": SALIDAS_4K / "piloto_HQ_i2v_nightcity_s01_4k.mp4",
                "P2": COMP_DIR / "wan22_hq_S12_calle_4k.mp4",
                "P3": COMP_DIR / "wan22_hq_P3_S02_4k.mp4",
                "P4": SALIDAS_4K / "piloto_HQ_s2v_dante_es_4k.mp4",
                "P5": SALIDAS_4K / "piloto_HQ_s2v_ines_es_4k.mp4",
                "P6": COMP_DIR / "wan22_hq_P6_S05_4k.mp4",
            },
        ),
        "hunyuan15": (
            "HunyuanVideo 1.5 (1080p SR)",
            "corto_30s_04_Hunyuan15_1080pSR_4k",
            True,
            {
                "P1": COMP_DIR / "hunyuan15_P1_S01_4k.mp4",
                "P2": COMP_DIR / "hunyuan15_P2_S12_4k.mp4",
                "P3": COMP_DIR / "hunyuan15_P3_S02_4k.mp4",
                "P4": COMP_DIR / "hunyuan15_P4_S04_4k.mp4",
                "P5": COMP_DIR / "hunyuan15_P5_S14_4k.mp4",
                "P6": COMP_DIR / "hunyuan15_P6_S05_4k.mp4",
            },
        ),
        "hibrido_local": (
            "Hibrido Local (MiniMax + S2V)",
            "corto_30s_05_Hibrido_Local_Optimo_4k",
            True,
            {
                "P1": COMP_DIR / "minimax_h3_S01_nightcity_4k.mp4",
                "P2": COMP_DIR / "minimax_h3_S12_calle_4k.mp4",
                "P3": COMP_DIR / "minimax_h3_P3_S02_4k.mp4",
                "P4": SALIDAS_4K / "piloto_HQ_s2v_dante_es_4k.mp4",
                "P5": SALIDAS_4K / "piloto_HQ_s2v_ines_es_4k.mp4",
                "P6": COMP_DIR / "minimax_h3_P6_S05_4k.mp4",
            },
        ),
    }

    built: dict[str, Path] = {}
    s01_s12_built: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="corto_30s_") as td:
        tmp_dir = Path(td)
        for key, (lbl, fname, voices, cmap) in maps.items():
            res = build_short(lbl, fname, cmap, voices, tmp_dir)
            if res is not None:
                built[key] = res

        # Mosaico especifico 2x2 de 10s (S01 + S12) con los 4 motores incluyendo HunyuanVideo 1.5
        s01_s12_planos = PLANOS[:2]
        for key in ("flow", "minimax_h3", "wan22_hq", "hunyuan15"):
            lbl, _, _, cmap = maps[key]
            sub = build_short(
                lbl,
                f"tmp_s01_s12_{key}",
                cmap,
                False,
                tmp_dir,
                planos=s01_s12_planos,
                out_dir=tmp_dir,
            )
            if sub is not None:
                s01_s12_built[key] = sub

        quad: list[tuple[str, Path]] = []
        if all(k in built for k in ("flow", "minimax_h3", "wan22_hq", "hunyuan15")):
            quad = [
                ("flow", built["flow"]),
                ("minimax_h3", built["minimax_h3"]),
                ("wan22_hq", built["wan22_hq"]),
                ("hunyuan15", built["hunyuan15"]),
            ]
        elif all(k in built for k in ("flow", "minimax_h3", "wan22_hq", "hibrido_local")):
            quad = [
                ("flow", built["flow"]),
                ("minimax_h3", built["minimax_h3"]),
                ("wan22_hq", built["wan22_hq"]),
                ("hibrido_local", built["hibrido_local"]),
            ]

        summary: dict[str, object] = {"shorts": {}, "splitscreen": None, "splitscreen_4motores_s01_s12": None}
        for k, p in built.items():
            summary["shorts"][k] = {"path": str(p), "probe": probe_media(p)}

        if quad:
            split_mp4 = OUT_CORTO_DIR / "comparativa_splitscreen_2x2_4k.mp4"
            build_splitscreen_2x2(quad, split_mp4)
            qa_png = QA_DIR / "qa_splitscreen_2x2.png"
            create_6shot_qa(split_mp4, qa_png)
            summary["splitscreen"] = {
                "path": str(split_mp4),
                "quad_order": [k for k, _ in quad],
                "qa_png": str(qa_png),
                "probe": probe_media(split_mp4),
            }

        if all(k in s01_s12_built for k in ("flow", "minimax_h3", "wan22_hq", "hunyuan15")):
            quad_4m = [
                ("flow", s01_s12_built["flow"]),
                ("minimax_h3", s01_s12_built["minimax_h3"]),
                ("wan22_hq", s01_s12_built["wan22_hq"]),
                ("hunyuan15", s01_s12_built["hunyuan15"]),
            ]
            split4_mp4 = OUT_CORTO_DIR / "comparativa_4motores_S01_S12_2x2_4k.mp4"
            build_splitscreen_2x2(quad_4m, split4_mp4)
            qa4_png = QA_DIR / "qa_4motores_S01_S12.png"
            create_2shot_qa(split4_mp4, qa4_png)
            summary["splitscreen_4motores_s01_s12"] = {
                "path": str(split4_mp4),
                "quad_order": [k for k, _ in quad_4m],
                "qa_png": str(qa4_png),
                "probe": probe_media(split4_mp4),
            }

    (QA_DIR / "resumen_montaje_30s.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[ALL DONE] Montaje comparativo 4K finalizado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
