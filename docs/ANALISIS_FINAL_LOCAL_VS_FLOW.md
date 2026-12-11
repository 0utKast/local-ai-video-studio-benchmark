# Análisis Definitivo — Vídeo IA Local (`RTX 5070 Ti 16 GB + 32 GB RAM`) vs. Google Flow

> **Fecha de cierre de pruebas:** `2026-12-11`  
> **Hardware real medido:** NVIDIA GeForce **RTX 5070 Ti (16 GB VRAM GDDR7, Blackwell `sm_120`)** + **31.76 GB RAM** + SSD `C:`  
> **Entrega estándar verificada:** Todos los clips comparativos exportados en **4K UHD (`3840×2160 @ 24 fps`, H.264 NVENC + AAC)** dentro de [`salidas_4k/corto_comparativo_30s/`](../salidas_4k/corto_comparativo_30s).

---

## 1. Resumen Comparativo de los 4 Motores Medidos

| Motor | Modo / Cuantización | Base nativa | Tiempo por clip (~5 s) | VRAM / Presión RAM | Audio nativo / *Lip-Sync* | Mejor uso hoy |
|---|---|---|---|---|---|---|
| **Google Flow (Veo)** | Nube comercial | `1080p @ 24 fps` | Minutos en nube (consume créditos) | `0 %` PC local | Audio ambiental nativo; diálogo sin *lip-sync* exacto a pista externa | **Planos amplios urbanos, acción compleja 3D y cámara cinematográfica libre** |
| **MiniMax H3** | Local `int8_convrot` + `Qwen3-VL 32B nvfp4` | **`1344×768 @ 24 fps`** | **`10.1 – 10.5 min`** (`606–631 s`) + `3.6 min` escalado 4K | `~14.0 GB` VRAM (estable en lote) | **Audio estéreo ambiental sincronizado** en una sola pasada; sin *lip-sync* dirigido por WAV | **Ganador local general para escenas `I2V`**, vehículos, atmósfera nocturna y velocidad/calidad |
| **Wan 2.2 HQ (`I2V` + `S2V`)** | Local `14B FP8` (20 pasos, `CFG 4.0–5.5`, sin LoRA 4-step) | `1280×720 @ 16 fps` (`I2V`) / `1024×576 @ 16 fps` (`S2V`) | **`40.9 – 41.2 min`** (`I2V`) / **`19.8 – 21.8 min`** (`S2V`) + `~1.2–2.1 min` 4K | `~6.3–11.5 GB` VRAM (estable en lote) | **El mejor *lip-sync* exacto** en ES/EN desde audio WAV real (`S2V` + `wav2vec2`) | **Planos cercanos / medios de diálogo** guiados por audio propio (`Wan 2.2 S2V HQ`) |
| **HunyuanVideo 1.5 (`1080p SR`)** | Local `fp8_e4m3fn` (`720p I2V` → `1080p Diffusion SR`) | `1920×1072 @ 24 fps` | **`1 h 05 min`** (clip 1) → **`3 h 45 min`** (clip 2) → **`> 5 h 30 min`** (clip 3) + `~6 min` 4K | `15.5 GB` VRAM + desborde a *swap* en `32 GB` RAM si no hay `/free` por clip | Sin audio nativo | **No compensa en lote en 32 GB RAM**: exige `/free` tras cada clip y tarda 6–22× más que MiniMax H3 |

---

## 2. Evaluación Plano a Plano del Corto Comparativo (`~29.75 s`, `P1–P6`)

Basada en la inspección directa de las hojas de contacto QA (`qa_4motores_S01_S12.png`, `qa_splitscreen_2x2.png` y hojas individuales en [`pruebas_piloto/corto_comparativo_30s/`](../pruebas_piloto/corto_comparativo_30s)):

1. **`P1` — Vuelo sobre Night City (`S01.png`):**
   - **Google Flow:** cámara orbital amplia en 3D con lluvia volumétrica y el personaje ascendiendo con total naturalidad por el cañón urbano. Sigue siendo el techo visual.
   - **MiniMax H3 (`10.3 min`):** el mejor motor local aquí; conserva los neones, carteles y rascacielos con gran nitidez y anima al personaje con movimiento de abrigo en `24 fps` + audio de viento/tormenta.
   - **HunyuanVideo 1.5 (`65.6 min`):** buena elevación vertical del personaje y cielo limpio, pero saturando ligeramente las altas luces de los carteles y a un coste temporal 6× mayor.
   - **Wan 2.2 HQ (`41.2 min`):** movimiento de cámara correcto, aunque más suave en detalle fino de edificios que Flow o MiniMax H3 y limitado a `16 fps` base.
2. **`P2` — Callejón vacío bajo la lluvia (`S12.png`):**
   - **Google Flow:** *Steadicam* profundo y fluido con reflejos reales en charcos y sensación de espacio 3D completo.
   - **HunyuanVideo 1.5 (`225.7 min`) y Wan 2.2 HQ (`40.9 min`):** logran un *travelling* frontal real entrando por el callejón, muy válido cinematográficamente (en Hunyuan más contrastado en reflejos; en Wan más fiel al color original).
   - **MiniMax H3 (`10.4 min`):** máxima nitidez de texturas, plantas y carteles + sonido de lluvia real, aunque la cámara avanza de forma más sutil/conservadora.
3. **`P3` — Carretera nocturna hacia Night City (`S02.png`):**
   - **MiniMax H3 (`10.5 min`):** **sorpresa positiva en local** — avanza con claridad sobre el asfalto dejando atrás el cartel `2.5KM`, revela las torres iluminadas al fondo e introduce un relámpago azul coherente en el cielo con audio de lluvia/tormenta.
   - **Wan 2.2 HQ (`41.2 min`):** plano demasiado estático; apenas desplaza la cámara sobre la escena.
4. **`P4` y `P5` — Diálogos (`S04` Dante y `S14` Inés con audio ES real):**
   - **Wan 2.2 S2V HQ (`19.8–21.8 min`):** **ganador absoluto en diálogo sincronizado**. Anima boca, mandíbula, parpadeo y cabeza exactamente al ritmo del audio real en español sin alterar su velocidad ni duración (`4.69 s` y `5.05 s`). En `S14` (Inés, primer plano sin manos) el resultado es muy competitivo frente a la nube.
   - **MiniMax H3 (`10.1 min`):** mantiene manos impecables en Dante (`S04`, dobladas en el regazo) y hace un *zoom-in* nítido en Inés (`S14`), pero al no estar condicionado por pista de voz, no sincroniza los labios con el diálogo de ElevenLabs.
   - *(Nota metodológica transparente sobre `S04A.mp4` de Flow: en el montaje original de Proyecto Ícaro, `S04A` muestra la llegada lateral hacia el puesto de Dante mientras nuestro keyframe local `S04.png` parte del plano frontal ya sentado; se documenta así en la comparativa para ser 100 % honestos.)*
5. **`P6` — Moto cyberpunk bajo la lluvia (`S05.png`):**
   - **Google Flow:** estela de luz roja estilo *Akira* ultra fluida y dinamismo de persecución impecable.
   - **MiniMax H3 (`10.1 min`):** **excelente resultado local** — el motorista adelanta limpiamente al camión celeste levantando agua de la rueda trasera, manteniendo la continuidad de todos los vehículos y generando audio de motor en lluvia.
   - **Wan 2.2 HQ (`40.8 min`):** propone un plano angular muy agresivo y vistoso hacia la rueda trasera, pero hace desaparecer bruscamente el camión que iba delante entre los primeros fotogramas.

---

## 3. Veredicto Práctico y Estrategia Recomendada

1. **¿Sustituye hoy el estudio local al 100 % a Google Flow?**
   - **No en planos héroe complejos:** en cámaras 3D amplias sobre ciudades densas, persecuciones complejas o interacciones con varios personajes, **Google Flow** sigue estando claramente por delante.
   - **Sí en un flujo híbrido inteligente (`60–75 %` de planos en local nocturno):**
     - **`Wan 2.2 S2V HQ` (`1024×576`, 20 pasos, `CFG 5.5`):** para todos los **planos de diálogo cercanos/medios** con voces propias de ElevenLabs (ES y EN). Evita el coste de Flow en diálogos y clava el *lip-sync* a la primera.
     - **`MiniMax H3` (`1344×768 @ 24 fps` + audio estéreo):** como **motor principal local `I2V`** para planos de ambiente, vehículos, lluvia y transiciones nocturnas (~10 min/clip, 4× más rápido que Wan 2.2 HQ y mejor nitidez general).
     - **Descartar `Wan 2.2 4-step LoRA` para entregas finales:** usar solo para pruebas rápidas de encuadre; con `CFG 1.0` ignora el negativo y deforma manos.
     - **Evitar `HunyuanVideo 1.5 1080p SR` en lotes largos con 32 GB RAM:** la etapa `1080p SR` cae en *swap* y dispara los tiempos a varias horas por clip.
2. **Regla de oro operativa en este equipo:**
   - Todo render pesado ocupa `11–15.5 GB` VRAM y gran parte de la RAM: **ejecutar siempre en colas nocturnas automatizadas con [`scripts/comfy_batch_render.py`](../scripts/comfy_batch_render.py)** mientras no se usa el ordenador.

---

## 4. Catálogo de Másters `4K UHD` Listos para el Videotutorial

Todos verificados con `ffprobe` a **`3840×2160 @ 24 fps`** (H.264 + AAC) en [`salidas_4k/corto_comparativo_30s/`](../salidas_4k/corto_comparativo_30s):

1. [`comparativa_splitscreen_2x2_4k.mp4`](../salidas_4k/corto_comparativo_30s/comparativa_splitscreen_2x2_4k.mp4) (`29.75 s`, `173.51 MB`) — Mosaico `2×2` sincronizado de los 6 planos: **Google Flow** | **MiniMax H3** | **Wan 2.2 HQ (`I2V+S2V`)** | **Híbrido Local Óptimo (`MiniMax + Wan S2V`)**.
2. [`comparativa_4motores_S01_S12_2x2_4k.mp4`](../salidas_4k/corto_comparativo_30s/comparativa_4motores_S01_S12_2x2_4k.mp4) (`10.04 s`, `68.32 MB`) — Mosaico `2×2` específico en `S01 + S12` enfrentando a los 4 motores incluyendo **HunyuanVideo 1.5 (`1080p SR`)**.
3. [`corto_30s_01_Google_Flow_4k.mp4`](../salidas_4k/corto_comparativo_30s/corto_30s_01_Google_Flow_4k.mp4) (`29.75 s`, `148.12 MB`)
4. [`corto_30s_02_MiniMax_H3_4k.mp4`](../salidas_4k/corto_comparativo_30s/corto_30s_02_MiniMax_H3_4k.mp4) (`29.75 s`, `154.97 MB`)
5. [`corto_30s_03_Wan22_HQ_I2V_S2V_4k.mp4`](../salidas_4k/corto_comparativo_30s/corto_30s_03_Wan22_HQ_I2V_S2V_4k.mp4) (`29.75 s`, `128.22 MB`)
6. [`corto_30s_05_Hibrido_Local_Optimo_4k.mp4`](../salidas_4k/corto_comparativo_30s/corto_30s_05_Hibrido_Local_Optimo_4k.mp4) (`29.75 s`, `150.82 MB`)
