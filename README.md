# Estudio de Vídeo IA Local (`ComfyUI + RTX 5070 Ti 16 GB`) vs. Google Flow

Repositorio oficial de *workflows* API JSON, scripts de ejecución nocturna desatendida, escalador GPU `4K UHD` y métricas reales del estudio comparativo entre motores locales (`MiniMax H3`, `Wan 2.2 HQ`, `HunyuanVideo 1.5`) y la nube comercial (`Google Flow`).

- **Portal central (artículos, cómics, mods y cursos):** [videotutoriales.com](https://videotutoriales.com/)
- **Noticia y ficha técnica completa en La Central:** [https://videotutoriales.com/posts/video-ia-local-vs-nube-4k.html](https://videotutoriales.com/posts/video-ia-local-vs-nube-4k.html)
- **Vídeo completo 4K UHD en YouTube:** [https://youtu.be/hbNVHjQBq0M](https://youtu.be/hbNVHjQBq0M)

---

## Vídeos Originales `4K UHD` sin Recompresión (Google Drive Público · 23 archivos / 1,24 GB)

Todos los másters generados durante las pruebas —sin recompresión de YouTube— están alojados para visionado directo en navegador y descarga original en:

- **Carpeta principal (23 vídeos 4K):** [Estudio_Video_IA_Local_4K_Comparativa](https://drive.google.com/drive/folders/18sqlZMjkHzFB4YwwV0QerUP9lIH-_KSh)
  - [`01_Corto_Comparativo_30s/`](https://drive.google.com/drive/folders/1H1HzVz3BGCpY3G2HTI3ERc-WUif7lXxT) (`6` vídeos · `823,96 MB`)
  - [`02_Comparativa_Motores_Planos/`](https://drive.google.com/drive/folders/1Ose7ZVO3ATnIhfA8J8vn_e3JbZLSHHPy) (`11` vídeos · `297,77 MB`)
  - [`03_Pilotos_4step_vs_HQ/`](https://drive.google.com/drive/folders/193SGkYyXWlfwiqWMraWZOcsjRgP2A-qT) (`6` vídeos · `121,38 MB`)

### Acceso directo a las 6 piezas clave de la comparativa (`3840×2160 @ 24 fps`)

| Archivo | Contenido | Enlace directo Google Drive |
|---|---|---|
| `comparativa_splitscreen_2x2_4k.mp4` | Mosaico `2×2` sincronizado (`29.75 s`): Flow · MiniMax H3 · Wan 2.2 HQ · Híbrido | [Ver / Descargar 4K](https://drive.google.com/file/d/1b6qViA8WvjR-sXbSmM3M5EDdPHUBeXVb/view) |
| `comparativa_4motores_S01_S12_2x2_4k.mp4` | Mosaico `2×2` en `S01 + S12` incluyendo **HunyuanVideo 1.5 (`1080p SR`)** | [Ver / Descargar 4K](https://drive.google.com/file/d/1ppbsm97ibQsZDury2J-Pty9TZFFxDicF/view) |
| `corto_30s_01_Google_Flow_4k.mp4` | Versión completa **Google Flow** (Nube) | [Ver / Descargar 4K](https://drive.google.com/file/d/17OlgpOasx3IxdDgDrLsCxqZk_C_AUa6i/view) |
| `corto_30s_02_MiniMax_H3_4k.mp4` | Versión completa **MiniMax H3** (`24 fps` + audio estéreo nativo) | [Ver / Descargar 4K](https://drive.google.com/file/d/1WNZ3vsv5bKYyWmqBZLB1wIIhzkCBJDyE/view) |
| `corto_30s_03_Wan22_HQ_I2V_S2V_4k.mp4` | Versión completa **Wan 2.2 HQ (`I2V + S2V`)** | [Ver / Descargar 4K](https://drive.google.com/file/d/1e0GWGACcIlaZwmH13mz6Qc1__I31BPu5/view) |
| `corto_30s_05_Hibrido_Local_Optimo_4k.mp4` | **Híbrido Local Óptimo** (`MiniMax H3` escenas + `Wan 2.2 S2V HQ` diálogos) | [Ver / Descargar 4K](https://drive.google.com/file/d/1BXVyglAjgqnc6f9zvo5INAYyI1wcQA3Y/view) |

El índice completo en JSON con los 23 identificadores y enlaces se encuentra en [`docs/DRIVE_LINKS_COMPARATIVA_4K.json`](docs/DRIVE_LINKS_COMPARATIVA_4K.json).

---

## Resumen de Resultados Medidos (`RTX 5070 Ti 16 GB · 32 GB RAM · ComfyUI 0.47.0`)

| Motor | Cuantización / Config | Base nativa | Tiempo por clip (~5 s) | Observación principal |
|---|---|---|---|---|
| **Google Flow (Veo)** | Nube comercial | `1080p @ 24 fps` | Minutos (créditos) | Techo visual en planos aéreos urbanos y reflejos 3D. |
| **MiniMax H3** | `int8_convrot` + `Qwen3-VL 32B nvfp4` | `1344×768 @ 24 fps` | `10.1 – 10.5 min` + `3.6 min` 4K | **Ganador local general `I2V`**: audio estéreo nativo, nitidez y estabilidad en lote (~14 GB VRAM). |
| **Wan 2.2 S2V HQ** | `14B FP8` (20 pasos, `CFG 5.5`) | `1024×576 @ 16 fps` → `24 fps` | `19.8 – 21.8 min` + `~1.5 min` 4K | **Ganador absoluto en *lip-sync* ES/EN** desde pista WAV externa real. |
| **Wan 2.2 I2V HQ** | `14B FP8` (20 pasos, `CFG 4.0`) | `1280×720 @ 16 fps` → `24 fps` | `40.9 – 41.2 min` + `~2.1 min` 4K | Buen *travelling* frontal (`S12`), pero ~4× más lento que MiniMax H3 y rompe vehículos en `S05`. |
| **HunyuanVideo 1.5 SR** | `fp8_e4m3fn` (`720p` → `1080p SR`) | `1920×1072 @ 24 fps` | `65.6 min` → `225.7 min` → `>330 min` | Colapsa en *swap* de disco sobre 32 GB RAM si no se ejecuta `POST /free` tras cada clip. |

Consulta el análisis detallado plano a plano en [`docs/ANALISIS_FINAL_LOCAL_VS_FLOW.md`](docs/ANALISIS_FINAL_LOCAL_VS_FLOW.md).

---

## Estructura del Repositorio

- `workflows/`: Plantillas API JSON validadas en ComfyUI `0.47.0` (`MiniMax H3`, `Wan 2.2 I2V/S2V/FLF2V` en modo rápido y HQ, `HunyuanVideo 1.5 1080p SR`).
- `scripts/`:
  - `comfy_batch_render.py`: Cliente de colas nocturnas API con `--skip-existing`, `POST /free` entre motores y escalado `4K` automático.
  - `escalar_4k_anime.py`: Superresolución GPU por teselas de `512 px` (`spandrel` + `4x-AnimeSharp` / `2x-AnimeSharpV4_RCAN`) y codificación `FFmpeg h264_nvenc`.
  - `montar_corto_comparativo_4k.py`: Ensamblador sincronizado de los montajes comparativos de 30 s y mosaicos `2×2` con cartelas.
  - `descargar_modelos_fase2.py` y `descargar_motores_nocturno.py`: Descarga verificada (`133,4 GB` en pesos cuantizados).
  - `verificar_comfyui.py` e `iniciar_comfyui.bat`: Verificación de entorno Blackwell `CUDA 13.0` y arranque local.
- `docs/`: Hoja de ruta, análisis final y catálogo completo de enlaces `4K` en Google Drive.

---

## English Overview

Open-source ComfyUI API workflows, unattended overnight batch rendering scripts, tiled GPU 4K upscaler, and empirical hardware benchmarks comparing local video generation (**RTX 5070 Ti 16 GB VRAM + 32 GB RAM**) against **Google Flow**. All 23 uncompressed `4K UHD` (`3840×2160`) comparison videos are publicly hosted on Google Drive (linked above and indexed in `docs/DRIVE_LINKS_COMPARATIVA_4K.json`). Full hub & write-up at [videotutoriales.com](https://videotutoriales.com/).
