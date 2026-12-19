import base64
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
API_URL = os.getenv("INSPECTOR_API_URL", "http://127.0.0.1:8000").rstrip("/")

DEFAULT_PROB_TH = 0.50
DEFAULT_REVIEW_TH = 0.25
DEFAULT_MIN_PX = 15

st.set_page_config(
    page_title="Inspección Kolector — Cliente FastAPI",
    page_icon="🔍",
    layout="wide",
)


def check_api_health() -> tuple[bool, dict | str]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        resp.raise_for_status()
        return True, resp.json()
    except requests.RequestException as exc:
        return False, str(exc)


def call_inspect_api(
    filename: str,
    raw_bytes: bytes,
    prob_th: float,
    review_th: float,
    min_px: int,
) -> dict:
    ext = Path(filename).suffix.lower()
    mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png"
    resp = requests.post(
        f"{API_URL}/inspect",
        files={"file": (filename, raw_bytes, mime)},
        data={
            "prob_th": str(prob_th),
            "review_th": str(review_th),
            "min_px": str(min_px),
            "include_images": "true",
            "source": "streamlit",
        },
        timeout=60,
    )
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
    return resp.json()


def render_verdict_banner(verdict: str, reason: str) -> None:
    if verdict == "FAIL":
        st.error(f"**VEREDICTO: FAIL** — {reason}")
    elif verdict == "REVISAR":
        st.warning(f"**VEREDICTO: REVISAR** — {reason}")
    else:
        st.success(f"**VEREDICTO: PASS** — {reason}")


st.title("Estación de Inspección de Calidad — Conmutadores Kolector")
st.caption("Streamlit → FastAPI (HTTP/JSON) → U-Net (ResNet18) ONNX Runtime (CPU) · SQLite")

api_ok, health_info = check_api_health()

# --- Barra lateral: estado del backend y reglas operativas ---
with st.sidebar:
    st.subheader("Estado del backend")
    if api_ok:
        st.success(f"API activa · `{health_info.get('model_file', 'ONNX')}`")
        st.caption(f"Swagger UI: {API_URL}/docs")
    else:
        st.error("API sin conexión")
        st.caption(
            f"No se pudo conectar a `{API_URL}`.\n"
            "Inicia FastAPI en otra terminal:\n"
            "`.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload`"
        )

    st.divider()
    st.header("Reglas de decisión")
    prob_th = st.slider("Umbral FAIL (prob_th)", 0.10, 0.95, DEFAULT_PROB_TH, 0.05)
    raw_review_th = st.slider("Umbral REVISAR (review_th)", 0.05, 0.95, DEFAULT_REVIEW_TH, 0.05)
    min_px = st.slider("Área mínima conectada (min_px)", 1, 300, DEFAULT_MIN_PX, 1)

    if raw_review_th > prob_th:
        st.warning(f"Se ajustó `review_th` a `{prob_th:.2f}` porque no debe superar a `prob_th`.")
        review_th = prob_th
    else:
        review_th = raw_review_th

    st.divider()
    st.markdown(
        "**Criterio de 3 zonas:**\n"
        f"- **FAIL:** área ≥ `{min_px} px` con prob ≥ `{prob_th:.2f}`\n"
        f"- **REVISAR:** área ≥ `{min_px} px` con prob ≥ `{review_th:.2f}`, o punto aislado ≥ `{prob_th:.2f}`\n"
        "- **PASS:** sin anomalías relevantes"
    )

# --- Pestañas principales ---
tab_inspect, tab_history = st.tabs(["Inspección", "Historial y Estadísticas (API / SQLite)"])

with tab_inspect:
    input_mode = st.radio(
        "Fuente de imágenes",
        ["Subir imagen(es)", "Seleccionar desde carpeta samples/"],
        horizontal=True,
    )

    items_to_run: list[tuple[str, bytes]] = []
    if input_mode == "Subir imagen(es)":
        uploaded_files = st.file_uploader(
            "Carga una o varias fotos de conmutadores (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            items_to_run = [(f.name, f.getvalue()) for f in uploaded_files]
    else:
        sample_files = (
            sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
            if SAMPLES_DIR.exists()
            else []
        )
        if not sample_files:
            st.info("La carpeta `samples/` está vacía o no existe. Pega ahí algunas imágenes de prueba.")
        else:
            selected_names = st.multiselect(
                "Elige una o varias muestras",
                options=[p.name for p in sample_files],
                default=[sample_files[0].name],
            )
            items_to_run = [(name, (SAMPLES_DIR / name).read_bytes()) for name in selected_names]

    run_clicked = st.button(
        "Enviar a API e inspeccionar",
        type="primary",
        width="stretch",
        disabled=(len(items_to_run) == 0 or not api_ok),
    )

    if run_clicked and items_to_run:
        run_results = []
        progress = st.progress(0.0, text="Enviando imágenes a FastAPI...")
        for idx, (fname, raw_bytes) in enumerate(items_to_run, start=1):
            try:
                payload = call_inspect_api(fname, raw_bytes, prob_th, review_th, min_px)
                run_results.append(payload)
            except Exception as exc:
                st.error(f"Error procesando `{fname}`: {exc}")
            progress.progress(idx / len(items_to_run), text=f"Procesada {idx}/{len(items_to_run)}: {fname}")
        progress.empty()
        st.session_state["last_results"] = run_results

    results = st.session_state.get("last_results", [])
    if results:
        if len(results) > 1:
            st.subheader(f"Resumen del lote ({len(results)} piezas)")
            summary_df = pd.DataFrame(results)[
                ["id", "filename", "verdict", "prob_max", "area_fail_px", "area_review_px", "latency_total_ms", "reason"]
            ]
            st.dataframe(summary_df, width="stretch", hide_index=True)

        for m in results:
            imgs_b64 = m.get("images_b64", {})
            expanded_default = len(results) == 1 or m["verdict"] != "PASS"
            with st.expander(f"#{m.get('id', '-')} · {m['filename']} — {m['verdict']}", expanded=expanded_default):
                render_verdict_banner(m["verdict"], m["reason"])

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Probabilidad máx.", f"{m['prob_max']:.3f}")
                c2.metric(f"Área FAIL (≥{m['prob_th']:.2f})", f"{m['area_fail_px']} px")
                c3.metric(f"Área REVISAR (≥{m['review_th']:.2f})", f"{m['area_review_px']} px")
                c4.metric("Latencia modelo (CPU)", f"{m['latency_total_ms']:.1f} ms")
                st.caption(
                    f"Desglose CPU → CLAHE: {m['latency_pre_ms']:.1f} ms · "
                    f"ONNX: {m['latency_inf_ms']:.1f} ms · "
                    f"Postproceso: {m['latency_post_ms']:.1f} ms · "
                    f"Tamaño original: {m['image_w']}×{m['image_h']} px"
                )

                if imgs_b64:
                    col1, col2, col3, col4 = st.columns(4)
                    col1.image(
                        base64.b64decode(imgs_b64["original_rgb"]),
                        caption="Original (640×256)",
                        width="stretch",
                    )
                    col2.image(
                        base64.b64decode(imgs_b64["clahe_rgb"]),
                        caption="Con CLAHE",
                        width="stretch",
                    )
                    col3.image(
                        base64.b64decode(imgs_b64["heatmap_rgb"]),
                        caption="Mapa de calor (Inferno)",
                        width="stretch",
                    )
                    col4.image(
                        base64.b64decode(imgs_b64["contours_rgb"]),
                        caption="Contornos (Amarillo=REVISAR, Rojo=FAIL)",
                        width="stretch",
                    )

with tab_history:
    if not api_ok:
        st.warning("Enciende el servidor FastAPI para consultar el historial y las estadísticas.")
    else:
        try:
            stats_resp = requests.get(f"{API_URL}/stats", timeout=5)
            stats_resp.raise_for_status()
            stats = stats_resp.json()

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total inspecciones", stats["total"])
            k2.metric("PASS", f"{stats['pass_count']} ({stats['pass_pct']}%)")
            k3.metric("REVISAR", f"{stats['review_count']} ({stats['review_pct']}%)")
            k4.metric("FAIL", f"{stats['fail_count']} ({stats['fail_pct']}%)")
            k5.metric("Latencia prom.", f"{stats['avg_latency_ms']:.1f} ms")

            if stats["total"] > 0:
                chart_df = pd.DataFrame(
                    {"Cantidad": [stats["pass_count"], stats["review_count"], stats["fail_count"]]},
                    index=["PASS", "REVISAR", "FAIL"],
                )
                st.bar_chart(chart_df)

            verdict_filter = st.selectbox("Filtrar por veredicto", ["Todos", "FAIL", "REVISAR", "PASS"])
            params = {"limit": 200}
            if verdict_filter != "Todos":
                params["verdict"] = verdict_filter

            hist_resp = requests.get(f"{API_URL}/history", params=params, timeout=5)
            hist_resp.raise_for_status()
            rows = hist_resp.json()["items"]

            if rows:
                df_hist = pd.DataFrame(rows)
                st.dataframe(df_hist, width="stretch", hide_index=True)

                csv_bytes = df_hist.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Descargar historial en CSV",
                    data=csv_bytes,
                    file_name="historial_inspecciones.csv",
                    mime="text/csv",
                )
            else:
                st.info("Todavía no hay registros que coincidan con este filtro.")

            st.divider()
            confirm_clear = st.checkbox("Confirmo que deseo borrar todo el historial de SQLite")
            if st.button("Limpiar historial", disabled=not confirm_clear, width="content"):
                del_resp = requests.delete(f"{API_URL}/history", timeout=5)
                del_resp.raise_for_status()
                st.session_state.pop("last_results", None)
                st.rerun()
        except requests.RequestException as exc:
            st.error(f"Error consultando la API: {exc}")