# hidrogel-cli

Herramienta de línea de comandos para analizar videos de descarga de un silo con trazadores de hidrogel. A partir del video detecta las partículas, arma sus trayectorias, calcula velocidades, construye un campo de velocidades por frame y ubica la zona de **transición** (partículas que empiezan a moverse pero todavía no están en caída libre).

## Requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- `ffmpeg` (solo para generar los videos en modo `--debug`)

```bash
uv sync
```

## Uso

```bash
uv run main.py -f video.tif -fps 80 -pxmm 10.5
```

| Argumento | Requerido | Descripción |
|---|---|---|
| `-f`, `--filepath` | sí | Video a analizar (cualquier formato que abra `pims`). |
| `-fps`, `--fps` | sí | Frames por segundo con los que se grabó el video. |
| `-pxmm`, `--px-per-mm` | sí | Calibración de la cámara: píxeles por milímetro. Junto con `--fps` convierte px/frame a mm/s. Hay que remedirla cada vez que se mueve la cámara: un valor incorrecto no da error, reescala silenciosamente todas las velocidades. |
| `-o`, `--outputs-folder` | no | Carpeta de resultados intermedios y finales (default `outputs/`). |
| `-s`, `--start-at-frame` | no | Descarta los frames anteriores a este (default `0`). |
| `-ct`, `--cut-top` | no | Píxeles a borrar (poner en negro) arriba de cada frame. |
| `-cb`, `--cut-bottom` | no | Píxeles a borrar abajo de cada frame. |
| `-d`, `--debug` | no | Muestra gráficos intermedios y genera los videos del campo de velocidades. |
| `--run-steps` | no | Pasos a ejecutar, separados por coma (default `1,2,3,4,5`). |

## Pipeline

Cada paso guarda su resultado en la carpeta de outputs, así se puede correr un paso aislado reutilizando la salida del anterior (por ejemplo `--run-steps 4,5`). Ojo: si se re-corre un paso intermedio, las salidas de los pasos posteriores quedan desactualizadas hasta volver a correrlos.

| # | Paso | Requiere | Genera |
|---|---|---|---|
| 1 | `preprocess`: resta el fondo (mínimo temporal por píxel) y estira el contraste | video | `preprocessed.tif` |
| 2 | `extract_features`: detecta los trazadores con Trackpy | `preprocessed.tif` | `features.csv` |
| 3 | `extract_velocities`: enlaza trayectorias, descarta las cortas o que no caen, y deriva con Savitzky-Golay | `features.csv` | `velocities.csv` |
| 4 | `calculate_velocity_field`: promedia las velocidades en una grilla de 25 px por frame | `velocities.csv` | `velocity_field.npz` (+ `velocity_field.mp4` con `--debug`) |
| 5 | `transition_velocity_area`: filtra outliers, deriva los umbrales del régimen de transición, etiqueta cada lectura y cuenta las partículas en transición por celda | `velocities.csv`, `velocity_field.npz` | `transition.csv`, `transition_area.npz` (+ `transition_field.mp4` y `transition_particles.mp4` con `--debug`) |

Las velocidades se guardan en px/frame; los umbrales del paso 5 se reportan en mm/s.

### Videos del paso 5

Con `--debug` el paso 5 genera dos videos del mismo fenómeno, con los **mismos colores** (gris = `static`, rojo = `transition`, verde = `fall`) y la misma velocidad de reproducción, así que un frame de uno corresponde al mismo frame del otro:

- `transition_field.mp4`: las **flechas** del campo de velocidades, coloreadas por régimen. Sirve para ver la forma del flujo.
- `transition_particles.mp4`: las **bolitas** donde realmente están, pintadas según el régimen con el que quedaron etiquetadas, con leyenda y el conteo por régimen en el título. Sirve para ver caer las bolitas y dónde aparece el frente de transición.

Los dos se renderizan 1 frame de cada 2 (`FRAME_STEP` en `src/plot_utils.py`) y se reproducen a 20 fps a propósito, bastante por debajo de la captura: la descarga es a los tirones y a velocidad real una ráfaga pasa antes de poder ver qué bolitas se movieron. Saltear un frame de cada dos no pierde ninguna ráfaga — una bolita en transición se queda en transición bastante más que dos frames (ver el debounce en `src/data/transition.py`).

### Umbrales de transición

Los dos bordes del régimen de transición se **miden** sobre las trayectorias en lugar de ajustarse a la distribución de velocidades:

- **`v_static`** (borde inferior): piso de ruido del tracker, medido sobre partículas que están quietas (radio local de trayectoria por debajo del valle de su distribución).
- **`hi`** (borde superior): primera velocidad en la que la aceleración alcanza el 90 % de la meseta de caída libre, medida sobre partículas con un arranque limpio.

Las lecturas se clasifican en `static` / `trans` / `fall` con un gate de posición y un debounce (en segundos, no frames) para evitar parpadeos de un solo frame.

## Estructura

```
main.py                    CLI: parsea argumentos y ejecuta los pasos
src/hidrogel_pipeline.py   una función por paso: lee/escribe archivos y plotea en debug
src/data/                  lógica de cálculo (preprocesado, tracking, velocidades, transición, histogramas)
src/model/                 dataclasses (VelocityField, TransitionThresholds, TransitionArea, ...)
src/plot_utils.py          animaciones (videos .mp4): campo de velocidades y bolitas etiquetadas
```

Los parámetros de detección y tracking (diámetro, `minmass`, `search_range`, etc.) son constantes al principio de `src/data/tracking.py` y siguen la tesis de Guido (§4.3.1).
