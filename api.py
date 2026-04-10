"""
api.py — FastAPI inference endpoint for the Retinal OCT classifier.

Start with:
    uvicorn api:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /predict        — Upload image, receive JSON prediction
    GET  /health         — Health check
    GET  /classes        — List class names and thresholds
    GET  /ensemble-info  — Ensemble checkpoint metadata

Optional Streamlit demo:
    streamlit run api.py -- --streamlit
"""

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

import io
import json
import logging
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image


import config

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Lazy-loaded model (avoid loading on import for lightweight Docker starts)
# ─────────────────────────────────────────────────────────────────────────────

_models = None
_thresholds = None
_device = None


def get_models_and_thresholds():
    global _models, _thresholds, _device
    if _models is None:
        from predict import load_ensemble_for_inference
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _models, _thresholds = load_ensemble_for_inference(_device)
    return _models, _thresholds, _device


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    app = FastAPI(
        title="Retinal OCT Classifier",
        description=(
            "Deep learning API for classifying retinal OCT images into "
            "CNV, DME, DRUSEN, or NORMAL. "
            "⚠ This system is not FDA-cleared and must not replace clinical judgment."
        ),
        version="1.0.0",
    )

    class PredictionResponse(BaseModel):
        predicted_class:          str
        confidence:               float
        threshold_adjusted_label: str
        ensemble_agreement:       float
        low_confidence:           bool
        class_probabilities:      Dict[str, float]
        clinical_disclaimer:      str

    DISCLAIMER = (
        "RESEARCH USE ONLY. This model is not FDA-cleared and must never replace "
        "the diagnostic judgment of a qualified ophthalmologist."
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "model": config.MODEL_NAME, "classes": config.CLASSES}

    @app.get("/classes")
    def classes():
        _, thresholds, _ = get_models_and_thresholds()
        return {
            "classes":    config.CLASSES,
            "thresholds": {c: t for c, t in zip(config.CLASSES, thresholds)},
        }

    @app.get("/ensemble-info")
    def ensemble_info():
        if not os.path.exists(config.ENSEMBLE_CONFIG_PATH):
            raise HTTPException(status_code=503, detail="Ensemble config not found.")
        with open(config.ENSEMBLE_CONFIG_PATH) as f:
            return json.load(f)

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: UploadFile = File(...)):
        # ── Input validation ──────────────────────────────────────────────────
        if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file type: {file.content_type}. Send JPEG or PNG.",
            )
        contents = await file.read()
        if len(contents) > 20 * 1024 * 1024:    # 20 MB limit
            raise HTTPException(status_code=413, detail="Image too large (max 20 MB).")

        # ── Open image ────────────────────────────────────────────────────────
        try:
            img = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Could not decode image: {e}")

        # ── Inference ─────────────────────────────────────────────────────────
        try:
            from predict import predict_image
            models, thresholds, device = get_models_and_thresholds()
            result = predict_image(img, models, thresholds, device, use_tta=config.USE_TTA)
        except Exception as e:
            logger.error(f"Inference error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

        return PredictionResponse(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            threshold_adjusted_label=result["predicted_class"],
            ensemble_agreement=result["ensemble_agreement"],
            low_confidence=result["low_confidence"],
            class_probabilities=result["class_probs"],
            clinical_disclaimer=DISCLAIMER,
        )

except ImportError:
    app = None
    logger.warning("FastAPI not installed. API endpoint unavailable. Install with: pip install fastapi uvicorn")


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit demo (optional)
# ─────────────────────────────────────────────────────────────────────────────

def run_streamlit():
    """Clinician-facing Streamlit demo app."""
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit not installed. Run: pip install streamlit")
        return

    st.set_page_config(
        page_title="Retinal OCT Classifier",
        page_icon="👁",
        layout="centered",
    )

    st.title("👁 Retinal OCT Image Classifier")
    st.markdown(
        """
        Upload an OCT scan to classify it as **CNV**, **DME**, **DRUSEN**, or **NORMAL**.

        > ⚠ **Clinical Disclaimer**: This tool is for research purposes only and is
        > **not FDA-cleared**. Results must be reviewed and confirmed by a qualified
        > ophthalmologist. Do not use for diagnostic decisions.
        """
    )

    uploaded_file = st.file_uploader("Upload OCT Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        with st.spinner("Running ensemble inference …"):
            try:
                from predict import predict_image
                models, thresholds, device = get_models_and_thresholds()
                result = predict_image(img, models, thresholds, device, use_tta=config.USE_TTA)
            except Exception as e:
                st.error(f"Inference failed: {e}")
                return

        st.subheader("Prediction")
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Class",  result["predicted_class"])
        col2.metric("Confidence",        f"{result['confidence']:.1%}")
        col3.metric("Ensemble Agreement", f"{result['ensemble_agreement']:.1%}")

        if result["low_confidence"]:
            st.warning("⚠ Low confidence prediction — manual review strongly recommended.")

        st.subheader("Class Probabilities")
        for cls, prob in result["class_probs"].items():
            st.progress(prob, text=f"{cls}: {prob:.2%}")

        # Grad-CAM
        if st.button("Generate Grad-CAM Explanation"):
            with st.spinner("Generating Grad-CAM …"):
                import tempfile
                from predict import predict_with_gradcam
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                    gcam_path = f.name
                predict_with_gradcam(img, models[0], result, gcam_path, device)
                st.image(gcam_path, caption="Grad-CAM Overlay", use_column_width=True)

        st.divider()
        st.caption(
            "This model was trained on the Kermany2018 OCT dataset and may not generalise "
            "to patients or devices not represented in that dataset."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--streamlit" in sys.argv:
        run_streamlit()
    else:
        # Start FastAPI with uvicorn
        try:
            import uvicorn
            uvicorn.run("api:app", host=config.API_HOST, port=config.API_PORT, reload=False)
        except ImportError:
            print("uvicorn not installed. Run: pip install uvicorn")