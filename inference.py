from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

# Parámetros idénticos al entrenamiento y exportación ONNX
IMG_H = 640
IMG_W = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_PROB_TH = 0.50
DEFAULT_REVIEW_TH = 0.25
DEFAULT_MIN_PX = 15


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decodifica bytes de imagen a BGR (soporta rutas con tildes y subida HTTP)."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("No se pudo decodificar la imagen. Verifica que sea PNG o JPG válido.")
    return img_bgr


def apply_clahe_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Aplica CLAHE solo al canal de luminosidad (L) en espacio LAB."""
    # Crear la instancia por llamada mantiene la función segura para hilos (FastAPI)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def max_connected_area(prob_map: np.ndarray, threshold: float) -> tuple[int, np.ndarray]:
    """Devuelve el área de la mancha contigua más grande y la máscara binaria."""
    bin_mask = (prob_map >= threshold).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    max_area = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_labels > 1 else 0
    return max_area, bin_mask


def build_overlays(
    clahe_bgr_res: np.ndarray,
    prob_map: np.ndarray,
    mask_fail: np.ndarray,
    mask_review: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera mapa de calor mezclado y visualización con contornos por zona."""
    clahe_rgb = cv2.cvtColor(clahe_bgr_res, cv2.COLOR_BGR2RGB)

    # Mapa de calor Inferno mezclado con la imagen CLAHE
    heat_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    heatmap_overlay = cv2.addWeighted(clahe_rgb, 0.45, heat_rgb, 0.55, 0)

    # Contornos: amarillo = REVISAR, rojo = FAIL (se dibuja rojo encima)
    contours_overlay = clahe_rgb.copy()
    cnts_rev, _ = cv2.findContours(mask_review, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts_fail, _ = cv2.findContours(mask_fail, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contours_overlay, cnts_rev, -1, (255, 193, 7), 2)
    cv2.drawContours(contours_overlay, cnts_fail, -1, (255, 45, 45), 2)

    return heatmap_overlay, contours_overlay


class InspectorEngine:
    """Motor reutilizable de inferencia U-Net (ONNX Runtime en CPU)."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"No se encontró el modelo ONNX en: {self.model_path}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 8
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        # Calentamiento inicial para no inflar la latencia de la primera inspección
        warmup = np.zeros((1, 3, IMG_H, IMG_W), dtype=np.float32)
        self.session.run(None, {self.input_name: warmup})

    def _preprocess(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img_eq = apply_clahe_bgr(img_bgr)
        img_res = cv2.resize(img_eq, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = np.expand_dims(norm.transpose(2, 0, 1), axis=0).astype(np.float32)
        return np.ascontiguousarray(tensor), img_res

    def inspect(
        self,
        img_bgr: np.ndarray,
        filename: str = "imagen.png",
        prob_th: float = DEFAULT_PROB_TH,
        review_th: float = DEFAULT_REVIEW_TH,
        min_px: int = DEFAULT_MIN_PX,
    ) -> dict[str, Any]:
        """Ejecuta preproceso, inferencia ONNX y clasificación PASS / REVISAR / FAIL."""
        if review_th > prob_th:
            raise ValueError("review_th no puede ser mayor que prob_th.")

        orig_h, orig_w = img_bgr.shape[:2]

        # 1. Preprocesamiento (CLAHE + resize + normalización ImageNet)
        t0 = time.perf_counter()
        tensor, clahe_bgr_res = self._preprocess(img_bgr)
        t1 = time.perf_counter()

        # 2. Inferencia ONNX Runtime (sigmoid ya incluido dentro del modelo)
        prob_map = self.session.run(None, {self.input_name: tensor})[0][0, 0]
        t2 = time.perf_counter()

        # 3. Postprocesamiento y regla de 3 zonas
        prob_max = float(prob_map.max())
        area_fail_px, mask_fail = max_connected_area(prob_map, prob_th)
        area_review_px, mask_review = max_connected_area(prob_map, review_th)

        if area_fail_px >= min_px:
            verdict = "FAIL"
            reason = f"Área conectada {area_fail_px} px ≥ {min_px} px con prob ≥ {prob_th:.2f}"
        elif area_review_px >= min_px:
            verdict = "REVISAR"
            reason = f"Sospecha media: área {area_review_px} px ≥ {min_px} px con prob ≥ {review_th:.2f}"
        elif prob_max >= prob_th:
            verdict = "REVISAR"
            reason = f"Punto de alta confianza (pmax={prob_max:.2f}), pero área {area_fail_px} px < {min_px} px"
        else:
            verdict = "PASS"
            reason = "Sin anomalías relevantes"

        t3 = time.perf_counter()

        # Visualizaciones fuera del cronómetro de inspección pura
        original_rgb = cv2.cvtColor(
            cv2.resize(img_bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        clahe_rgb = cv2.cvtColor(clahe_bgr_res, cv2.COLOR_BGR2RGB)
        heatmap_rgb, contours_rgb = build_overlays(clahe_bgr_res, prob_map, mask_fail, mask_review)

        metrics = {
            "filename": filename,
            "verdict": verdict,
            "reason": reason,
            "prob_max": round(prob_max, 4),
            "area_fail_px": area_fail_px,
            "area_review_px": area_review_px,
            "prob_th": round(float(prob_th), 2),
            "review_th": round(float(review_th), 2),
            "min_px": int(min_px),
            "latency_pre_ms": round((t1 - t0) * 1000.0, 2),
            "latency_inf_ms": round((t2 - t1) * 1000.0, 2),
            "latency_post_ms": round((t3 - t2) * 1000.0, 2),
            "latency_total_ms": round((t3 - t0) * 1000.0, 2),
            "image_w": int(orig_w),
            "image_h": int(orig_h),
        }

        return {
            "metrics": metrics,
            "images": {
                "original_rgb": original_rgb,
                "clahe_rgb": clahe_rgb,
                "heatmap_rgb": heatmap_rgb,
                "contours_rgb": contours_rgb,
            },
        }