# Inspección Automatizada de Defectos en Conmutadores (KolektorSDD2)

Sistema end-to-end de visión artificial para detección de grietas y microfisuras en conmutadores cobre-resina (**KolektorSDD2**), diseñado para correr en **CPU sin GPU dedicada** mediante **ONNX Runtime**, expuesto detrás de una API REST con **FastAPI**, interfaz de operador en **Streamlit**, trazabilidad en **SQLite** y despliegue con **Docker Compose**.

## Arquitectura

```text
[Operador] ──► Streamlit (app.py :8501) ── HTTP/JSON ──► FastAPI (api.py :8000)
                                                            ├── inference.py  (CLAHE + ONNX Runtime CPU)
[Swagger UI /docs o cliente externo] ─────────────────────► └── database.py   (SQLite persistente)
```

- **`inference.py`**: Preprocesamiento **CLAHE** (canal L en LAB), redimensionado a `640×256`, inferencia ONNX Runtime (`intra_op_num_threads=8`), componentes conectados y regla de decisión de 3 zonas.
- **`database.py`**: Persistencia en SQLite (`timestamp`, veredicto, motivo, `prob_max`, áreas en píxeles, umbrales usados, desglose de latencia y `source`). Configurable mediante `INSPECTOR_DB_PATH`.
- **`api.py`**: Servicio REST con carga única del modelo en `lifespan`, inferencia fuera del *event loop* (`run_in_threadpool`), validación de archivos y documentación automática OpenAPI/Swagger (`/docs`).
- **`app.py`**: Cliente ligero en Streamlit (sin importar ONNX, OpenCV ni SQLite) que consume la API por HTTP/JSON, renderiza las 4 vistas (Original, CLAHE, Mapa de calor, Contornos), KPIs y exportación a CSV.
- **`app_standalone.py`**: Respaldo opcional de la Etapa 1 (Streamlit conectado directo a ONNX y SQLite).

## Dataset y Partición

**KolektorSDD2** presenta un desbalance cercano al entorno real de planta (~11% defectos):

| Partición | Total | Defectuosas | Sanas | Uso |
| :--- | :---: | :---: | :---: | :--- |
| Train (80% estratificado del train oficial) | ~1,865 | ~197 | ~1,668 | Entrenamiento con aumentaciones |
| Val (20% estratificado del train oficial) | ~466 | ~49 | ~417 | Selección de checkpoint y *early stopping* |
| Test oficial intacto | 1,004 | 110 (11.0%) | 894 (89.0%) | Evaluación final honesta |

> **Nota sobre datos:** el dataset completo no se incluye en este repositorio; `samples/` contiene únicamente unas pocas imágenes de prueba. Crédito al dataset público **KolektorSDD2**.

## Evolución de Modelos y Resultados (Test Oficial)

Se partió de un detector de cajas (`YOLO11n`) y, ante la dificultad de encuadrar microfisuras muy delgadas con pérdida de caja (`box_loss`), se migró a segmentación semántica pura (**U-Net con encoder ResNet18**) usando directamente las máscaras `_GT.png` sin convertirlas a polígonos.

| Iteración | Modelo | Preproceso | Precision | Recall | mAP@50 / Pixel Dice | Notas clave |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| v1 (Baseline) | YOLO11n (`conf=0.25`, 50 ép.) | Crudo | `0.5823` | `0.3866` | mAP@50 `0.3159` (mAP@50-95 `0.1288`) | Punto de referencia base (por caja) |
| v2 | YOLO11n (`conf=0.25`, 100 ép.) | CLAHE | `0.6203` | `0.4118` | mAP@50 `0.3545` (mAP@50-95 `0.1324`) | Mejor YOLO; mejora contraste en resina oscura (por caja) |
| v3 | YOLO11s (`conf=0.25`, `imgsz=800`, `mosaic=0.0`, `scale=0.2`) | CLAHE | `0.4429` | `0.2605` | mAP@50 `0.2016` (mAP@50-95 `0.0797`) | Sobreajuste y brecha de lote; descartado (por caja) |
| **Final** | **U-Net (ResNet18)** | **CLAHE** | **`0.8793`** (pieza) | **`0.9273`** (pieza) | **Pixel Dice `0.7976`** (IoU `0.6633`) | **F1 pieza `0.9027`** (`prob_th=0.50`, `min_px=15`); `102/110` defectos atrapados (`8` FN, `14` FP de `894` sanas) |

> **Distinción de métricas:** los valores de **YOLO** se midieron **por caja** (`conf=0.25`), mientras que los de **U-Net** se reportan **por píxel** (`prob >= 0.50`, donde Pixel Precision = `0.8339` y Pixel Recall = `0.7643`) y **por pieza** (*PASS/FAIL*).

### Auditoría a nivel pieza — U-Net (ResNet18) + CLAHE (`prob_th=0.50`, `min_px=15`)

- **Defectos detectados (TP):** `102 / 110` (**92.7% Recall**)
- **Escapes (FN):** `8 / 110` (7.3%)
- **Falsas alarmas (FP):** `14 / 894` piezas sanas

## Regla de Decisión de 3 Zonas (Seguridad Operativa)

Para mitigar el costo asimétrico de dejar pasar una grieta (riesgo de arco eléctrico) frente a una revisión manual, la app agrega una zona intermedia **`REVISAR`**:

- **FAIL:** área conectada ≥ `min_px` (default `15 px`) con probabilidad ≥ `prob_th` (default `0.50`).
- **REVISAR:** área conectada ≥ `min_px` con probabilidad ≥ `review_th` (default `0.25`), **o** un punto aislado ≥ `prob_th` con área menor a `min_px`.
- **PASS:** sin anomalías relevantes.

## Despliegue ONNX y Rendimiento en CPU

El modelo final se exportó a `models/unet_resnet18_clahe.onnx` (**57.31 MB**, `float32`, entrada `1×3×640×256`, capa `sigmoid` integrada dentro del grafo ONNX).

- **Paridad PyTorch vs. ONNX:** diferencia máxima `2.50e-06`.
- **Kaggle CPU (Intel Xeon @ 2.00 GHz, 4 hilos):** `137.43 ms/pieza` (`CLAHE: 8.48 ms` · `ONNX: 128.16 ms` · `Post: 0.79 ms`, ~`7.3 FPS`).
- **Benchmark aislado de hilos (laptop local, 12 hilos lógicos, entrada `640×256`):**
  - `1 hilo`: `236.1 ms` · `2 hilos`: `118.1 ms` · `4 hilos`: `82.4 ms` · `default (12)`: `83.8 ms` · **`8 hilos`: `63.5 ms`**
- **Sistema completo en Docker Compose (FastAPI + Streamlit + SQLite, 37 inspecciones):** **`79.5 ms/pieza`** promedio (~`12.6 piezas/s`).

## Endpoints de la API (`api.py`)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Estado de la API y verificación de carga del modelo ONNX |
| `POST` | `/inspect` | Recibe imagen (`PNG`/`JPG`) y umbrales; devuelve veredicto, métricas, `id` y opcionalmente las 4 imágenes en Base64 (`include_images=true`) |
| `GET` | `/history` | Historial de inspecciones en SQLite (filtro opcional por `verdict` y `limit`) |
| `GET` | `/stats` | Conteos, porcentajes por veredicto y latencia promedio |
| `DELETE` | `/history` | Limpia la tabla de inspecciones |

## Cómo ejecutarlo

### Opción 1: Docker Compose (recomendado)

Requisitos: Docker Desktop (con WSL 2 habilitado en Windows).

```bash
git clone [https://github.com/TU-USUARIO/kolector-inspection.git](https://github.com/TU-USUARIO/kolector-inspection.git)
cd kolector-inspection
docker compose up --build -d
```

Abre en tu navegador:
- **Estación de inspección (Streamlit):** `http://localhost:8501`
- **Documentación interactiva (Swagger UI):** `http://localhost:8000/docs`

> *Nota:* dentro de la barra lateral de Streamlit el enlace interno muestra `http://api:8000/docs` (nombre del servicio en la red de Docker). Desde el navegador del host usa siempre `http://localhost:8000/docs`.

Para verificar estado o apagar sin perder `data/inspections.db`:

```bash
docker compose ps
docker compose down
```

### Opción 2: Local en Windows (PowerShell + `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Terminal 1 — Backend (FastAPI):
```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 — Frontend (Streamlit):
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

*(Nota Windows 11: se usa `python -m` para evitar bloqueos de Smart App Control sobre lanzadores `.exe` sin firma, y `pandas==2.3.3` en `requirements.txt` por compatibilidad con Python 3.14. En Docker se usa `python:3.12-slim`.)*

## Capturas

<!-- Guarda tus capturas en una carpeta docs/ y descomenta estas líneas:
![Estación Streamlit](docs/streamlit_inspect.png)
![Historial y métricas en Docker](docs/streamlit_history.png)
![Swagger UI FastAPI](docs/swagger_ui.png)
-->

## Limitaciones y Trabajo Futuro

- **Tasa de escape en producción crítica:** `8 / 110` FN (7.3%) es sólido para un proyecto de portafolio, pero insuficiente para operación totalmente autónoma sin revisión humana o mayor cantidad de datos de defecto.
- **Optimización Edge adicional:** cuantización estática **INT8** en ONNX Runtime para reducir peso y latencia en CPU (revalidando Recall y Dice).
- **Escalado industrial:** migración de SQLite a PostgreSQL para escritura concurrente multi-cámara y tableros de supervisión (Grafana / Power BI).
- **Estabilidad de cookies en Streamlit:** fijar `STREAMLIT_SERVER_COOKIE_SECRET` en `docker-compose.yml` para evitar invalidación de `_streamlit_xsrf` al recrear contenedores.