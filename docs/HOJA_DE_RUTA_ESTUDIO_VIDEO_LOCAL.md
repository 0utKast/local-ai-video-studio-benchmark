# Hoja de Ruta — Estudio de Video IA Local (`ComfyUI + Wan 2.2 + LTX-2`)

> **Objetivo:** Sustituir el **75–85 %** de los planos generados en la nube (Google Flow) por un estudio de vídeo IA **100 % local, gratuito y automatizable por API (`localhost:8188`)** reutilizable desde todos los proyectos de modding (`Mods_cyberpunk2077`, `Mods_Starfield`, `Mods_Fallout`), reservando los créditos restantes de Google Flow únicamente para los planos de acción extrema 360°.

---

## 1. Hardware Real Verificado del Equipo (Baseline 2026-12-09)

| Componente | Especificación verificada | Implicación para vídeo IA local |
|---|---|---|
| **GPU** | **NVIDIA GeForce RTX 5070 Ti** (`16303 MiB` = **16 GB VRAM GDDR7**, Arquitectura Blackwell, Driver `621.47`) | Requiere PyTorch con CUDA compatible con Blackwell (`sm_120`). Los modelos de vídeo de 14B en `BF16` hacen *OOM*, pero las variantes `5B` y cuantizaciones **`GGUF Q4_K_M / Q5_K_M`** o **`FP8`** corren de forma fluida. |
| **RAM de sistema** | **31.8 GB (`32 GB`)** | Permite *offloading* limpio a CPU/RAM de codificadores pesados (`umt5_xxl_fp8`) y capas DiT en modelos de 14B cuantizados sin colapsar Windows. |
| **Disco `C:\`** | **`458.5 GB` libres** (SSD sistema) | Espacio amplio para ComfyUI, entorno Python/CUDA y cachés temporales. |
| **Disco `W:\`** | **`1678.6 GB` libres** (`1.68 TB`) | Ideal si preferimos alojar los pesos grandes (`30–60 GB`) o los másters 4K de vídeo en `W:\` mediante `extra_model_paths.yaml`. |

---

## 2. Matriz de Modelos Recomendados para 16 GB VRAM

| Uso principal en cortos | Modelo local recomendado | Formato en 16 GB VRAM | Ventaja clave frente a Google Flow |
|---|---|---|---|
| **Planos de diálogo con sincronía labial exacta** | **`Wan 2.2 S2V` *(Speech-to-Video)*** *(alternativa: `InfiniteTalk` / `FantasyTalking`)* + `wav2vec2_large_english` | **`GGUF Q4_K_M` / `Q5_K_M`** o **`FP8`** + `umt5_xxl_fp8_e4m3fn` (`24–30 fps`) | **Mejor que Flow para diálogos:** toma **imagen anime base + audio exacto de ElevenLabs** y anima labios, parpadeo y cabeza ajustados al fonema (EN y ES salen clavados desde el mismo fotograma clave sin recortes de boca ni ajuste manual de velocidad). |
| **Planos cinematográficos, *Image-to-Video* y *First → Last Frame*** | **`Wan 2.2`** (`TI2V-5B` nativo o `I2V-A14B` cuantizado) | `TI2V-5B` nativo en VRAM o `I2V-A14B` en **`GGUF` / `FP8`** con *CPU offload* (`--normalvram`) | Máxima fidelidad estética anime open-source (**licencia Apache 2.0**) y control equivalente al flujo «imagen inicial → imagen final» de Google Flow. |
| **Planos rápidos de ambiente, lluvia, tráfico y sonido** | **`LTX-2 / LTX-2.5`** | **`FP8`** cuantizado | Mucho más rápido en RTX 5070 Ti y capaz de generar vídeo + audio/foley ambiental sincronizado en una sola pasada. |

---

## 3. Estrategia Híbrida y Expectativas Realistas

1. **Dónde iguala o supera a Google Flow:**
   - Todos los planos de **diálogo** (`Wan 2.2 S2V` guiado por el `.ogg`/`.wav` real de ElevenLabs).
   - **Planos de atmósfera**, lluvia nocturna, hologramas, consolas, travellings suaves y transiciones entre dos ilustraciones (*First → Last Frame*).
   - **Ejecución nocturna en lote:** ComfyUI expone una API REST/WebSocket en `http://127.0.0.1:8188`, lo que permite que un script Python enviado por cualquiera de nuestros proyectos (`proyecto_icaro`, `vascos_secret`, etc.) encole 15 o 20 tomas seguidas sin intervención manual.
2. **Dónde Google Flow sigue siendo superior:**
   - Tomas largas de **acción aérea o persecución 360° compleja** con varios personajes moviéndose libremente en espacio 3D.
3. **Flujo de resolución y tiempos estimados en RTX 5070 Ti (`16 GB`):**
   - **Generación de muestreo en difusión:** `512p–720p` (`~1 a 4 min` por clip de `5–8 s` según modelo y pasos) — evitar generar `1080p` nativo directo durante el muestreo de difusión en 16 GB para prevenir picos de latentes *OOM*.
   - **Postproceso obligatorio en local:** escalado anime de alta nitidez (p. ej. `4x-AnimeSharp` / modelo ESRGAN dedicado + `FFmpeg NVENC`) hasta **`3840×2160 @ 24 fps`** (horizontal `16:9` para cortos maestros o `2160×3840` vertical `9:16` para YouTube Shorts).
   - **Ojo en animación anime (`S2V`):** configurar siempre **24 fps** (o 30 fps) en lugar de 16 fps por defecto para que los movimientos labiales pequeños del estilo anime no se vean lentos o masticados.

---

## 4. Plan de Implementación por Fases

### Fase 1 — Instalación limpia de ComfyUI y soporte Blackwell (RTX 5070 Ti)
1. Verificar si los pesos/modelos se guardan en `C:\Users\educa\Documents\Estudio_Video_IA_Local\models` o en `W:\AI_Video_Models\` (enlazado con `extra_model_paths.yaml` para no cargar `C:\`).
2. Instalar **ComfyUI** limpio con Python + PyTorch CUDA compatible con Blackwell (`RTX 5070 Ti`), evitando conflictos con otros entornos del sistema.
3. Instalar los nodos esenciales:
   - `ComfyUI-Manager`
   - `ComfyUI-WanVideoWrapper` (Kijai) y/o nodos nativos actualizados de `Wan 2.2`
   - `ComfyUI-KJNodes`
   - `ComfyUI-GGUF`
4. Crear script lanzador externo `scripts/iniciar_comfyui.bat` (el usuario arranca ComfyUI manualmente en una terminal externa para no bloquear al agente).
5. Arrancar y confirmar `http://127.0.0.1:8188/system_stats` viendo `NVIDIA GeForce RTX 5070 Ti` con ~16 GB VRAM y `0` errores de importación.

### Fase 2 — Descarga de pesos cuantizados (`GGUF / FP8`) y codificadores
1. **Text & Audio Encoders:** `umt5_xxl_fp8_e4m3fn` + `CLIP/Vision` + `wav2vec2_large_english` (y soporte multilingüe ES/EN).
2. **VAE + Modelos de vídeo:**
   - `Wan 2.2 S2V` (`GGUF Q4_K_M` o `FP8`) para diálogo guiado por audio.
   - `Wan 2.2 TI2V-5B` (o `I2V-A14B` cuantizado) para planos I2V y *First → Last Frame*.
   - *(Opcional en la misma tanda o segunda pasada)* `LTX-2 / LTX-2.5 FP8` + modelos *upscaler* anime (`4x-AnimeSharp`).
3. Presupuesto estimado en disco: **~30–45 GB** iniciales.

### Fase 3 — Prueba piloto comparativa real (`pruebas_piloto/`)
Usar activos reales ya probados de *Proyecto Ícaro* para medir calidad visual, tiempos reales y uso de VRAM frente a Google Flow:
1. **Piloto A (Diálogo `S2V`):** Imagen anime base + clip real de voz ElevenLabs (EN y ES) → verificar sincronía labial nativa sin tocar velocidad de audio ni recortar bocas.
2. **Piloto B (*Image-to-Video* / *First→Last Frame*):** Imagen de Night City / escena anime → verificar coherencia de movimiento, ausencia de *artefactos* y nitidez tras el reescalado a **4K UHD (`3840×2160 @ 24 fps`)** en `salidas_4k/`.
3. Consolidar los resultados y parámetros óptimos (`cfg`, pasos, resolución base, flags VRAM) en [`memoria/MEMORIA_INDICE.md`](../memoria/MEMORIA_INDICE.md).

### Fase 4 — Automatización por API compartida para todos los mods (`scripts/comfy_batch_render.py`)
1. Crear `scripts/comfy_batch_render.py` leyendo plantillas JSON de `workflows/` e inyectando imagen(es), audio, *prompt*, semilla y ruta de salida vía API local de ComfyUI (`127.0.0.1:8188`).
2. Exponer una interfaz CLI simple (`--workflow s2v --image ... --audio ... --out ...`) para que cualquier proyecto externo (`Mods_cyberpunk2077`, `Mods_Starfield`, `Mods_Fallout`) pueda generar sus tomas locales en bloque y pasarlas directamente a sus scripts de montaje 4K con `FFmpeg`.

---

## 5. Normas Técnicas del Estudio
- **ComfyUI siempre en terminal externa:** El servidor (`scripts/iniciar_comfyui.bat`) lo inicia el usuario manualmente en su propia ventana para mantener trazas visibles y no bloquear al agente.
- **Másters finales siempre en 4K UHD (`3840×2160` o `2160×3840` en Shorts):** Generación segura en `512p–720p` + escalado anime limpio + exportación NVENC 4K.
- **Permisos abiertos y licencias claras:** Priorizar modelos open-weight con licencia permisiva (`Apache 2.0` en Wan 2.2; LTX Community License conforme a umbrales) y acreditar herramientas en entregas públicas.
- **Automatización primero:** Todo flujo validado en la interfaz gráfica de ComfyUI se exporta en formato *API JSON* a `workflows/` para su ejecución repetible por script Python.
