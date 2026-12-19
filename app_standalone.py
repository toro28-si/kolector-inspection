from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from database import clear_history, get_history, get_stats, init_db, save_inspection
from inference import (
    DEFAULT_MIN_PX,
    DEFAULT_PROB_TH,
    DEFAULT_REVIEW_TH,
    InspectorEngine,
    decode_image_bytes,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "unet_resnet18_clahe.onnx"
SAMPLES_DIR = BASE_DIR / "samples"

st.set_page_config(
    page_title="Inspección Kolector — U-Net ONNX",
    page_icon="🔍",
    layout="wide",
)

init_db()


@st.cache_resource
def load_engine() -> InspectorEngine:
    return InspectorEngine(MODEL_PATH)


def render_verdict_banner(verdict: str, reason: str) -> None:
    if verdict == "FAIL":
        st.error(f"**VEREDICTO: FAIL** — {reason}")
    elif verdict == "REVISAR":
        st.warning(f"**VEREDICTO: REVISAR** — {reason}")
    else:
        st.success(f"**VEREDICTO: PASS** — {reason}")


st.title("Estación de Inspección de Calidad — Conmutadores Kolector")
st.caption("Segmentación semántica U-Net (ResNet18) · CLAHE · ONNX Runtime (CPU) · SQLite")

if not MODEL_PATH.exists():
    st.error(f"No se encontró el modelo en `{MODEL_PATH}`. Copia `unet_resnet18_clahe.onnx` a la carpeta `models/`.")
    st.stop()

engine = load_engine()

# --- Barra lateral: reglas operativas ---
with st.sidebar:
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
tab_inspect, tab_history = st.tabs(["Inspección", "Historial y Estadísticas (SQLite)"])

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
        "Inspeccionar y guardar en historial",
        type="primary",
        width="stretch",
        disabled=len(items_to_run) == 0,
    )

    # Guardamos en session_state para evitar duplicados en SQLite al mover sliders
    if run_clicked and items_to_run:
        run_results = []
        progress = st.progress(0.0, text="Analizando imágenes...")
        for idx, (fname, raw_bytes) in enumerate(items_to_run, start=1):
            try:
                img_bgr = decode_image_bytes(raw_bytes)
                result = engine.inspect(
                    img_bgr,
                    filename=fname,
                    prob_th=prob_th,
                    review_th=review_th,
                    min_px=min_px,
                )
                row_id = save_inspection(result["metrics"], source="streamlit")
                result["metrics"]["id"] = row_id
                run_results.append(result)
            except Exception as exc:
                st.error(f"Error procesando `{fname}`: {exc}")
            progress.progress(idx / len(items_to_run), text=f"Procesada {idx}/{len(items_to_run)}: {fname}")
        progress.empty()
        st.session_state["last_results"] = run_results

    results = st.session_state.get("last_results", [])
    if results:
        if len(results) > 1:
            st.subheader(f"Resumen del lote ({len(results)} piezas)")
            summary_df = pd.DataFrame([r["metrics"] for r in results])[
                ["id", "filename", "verdict", "prob_max", "area_fail_px", "area_review_px", "latency_total_ms", "reason"]
            ]
            st.dataframe(summary_df, width="stretch", hide_index=True)

        for res in results:
            m = res["metrics"]
            imgs = res["images"]
            expanded_default = len(results) == 1 or m["verdict"] != "PASS"
            with st.expander(f"#{m.get('id', '-')} · {m['filename']} — {m['verdict']}", expanded=expanded_default):
                render_verdict_banner(m["verdict"], m["reason"])

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Probabilidad máx.", f"{m['prob_max']:.3f}")
                c2.metric(f"Área FAIL (≥{m['prob_th']:.2f})", f"{m['area_fail_px']} px")
                c3.metric(f"Área REVISAR (≥{m['review_th']:.2f})", f"{m['area_review_px']} px")
                c4.metric("Latencia total", f"{m['latency_total_ms']:.1f} ms")
                st.caption(
                    f"Desglose CPU → CLAHE: {m['latency_pre_ms']:.1f} ms · "
                    f"ONNX: {m['latency_inf_ms']:.1f} ms · "
                    f"Postproceso: {m['latency_post_ms']:.1f} ms · "
                    f"Tamaño original: {m['image_w']}×{m['image_h']} px"
                )

                col1, col2, col3, col4 = st.columns(4)
                col1.image(imgs["original_rgb"], caption="Original (640×256)", width="stretch")
                col2.image(imgs["clahe_rgb"], caption="Con CLAHE", width="stretch")
                col3.image(imgs["heatmap_rgb"], caption="Mapa de calor (Inferno)", width="stretch")
                col4.image(
                    imgs["contours_rgb"],
                    caption="Contornos (Amarillo=REVISAR, Rojo=FAIL)",
                    width="stretch",
                )

with tab_history:
    stats = get_stats()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total inspecciones", stats["total"])
    k2.metric("PASS", stats["pass_count"])
    k3.metric("REVISAR", stats["review_count"])
    k4.metric("FAIL", stats["fail_count"])
    k5.metric("Latencia prom.", f"{stats['avg_latency_ms']:.1f} ms")

    if stats["total"] > 0:
        chart_df = pd.DataFrame(
            {
                "Cantidad": [stats["pass_count"], stats["review_count"], stats["fail_count"]],
            },
            index=["PASS", "REVISAR", "FAIL"],
        )
        st.bar_chart(chart_df)

    verdict_filter = st.selectbox("Filtrar por veredicto", ["Todos", "FAIL", "REVISAR", "PASS"])
    rows = get_history(limit=200, verdict=None if verdict_filter == "Todos" else verdict_filter)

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
        clear_history()
        st.session_state.pop("last_results", None)
        st.rerun()