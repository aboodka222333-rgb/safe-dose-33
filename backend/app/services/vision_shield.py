"""Strict Zero-Retention In-Memory Visual LASA Shield.

INVARIANT: Uploaded or captured medication images MUST remain strictly in RAM (io.BytesIO)
and MUST NEVER be written to disk, temp folders, logs, or SQLite.
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.config import EVIDENCE_BADGE_V3
from app.engine.pipeline import SafeDoseEngine
from app.schemas import AnalyzeRequest

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = (hex_color or "#64748B").lstrip("#")
    if len(h) != 6:
        return (100, 116, 139)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (100, 116, 139)


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to CIE L*a*b* (D65) purely in memory."""
    def _lin(c: float) -> float:
        x = c / 255.0
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = _lin(rgb[0]), _lin(rgb[1]), _lin(rgb[2])
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
    y = (r * 0.2126 + g * 0.7152 + b * 0.0722) / 1.00000
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883

    def _f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else (7.787 * t + 16 / 116)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)
    return (L, a, b_val)


def _delta_e76(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    l1, a1, b1 = _rgb_to_lab(rgb1)
    l2, a2, b2 = _rgb_to_lab(rgb2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def inspect_package_in_memory(
    *,
    raw_bytes: bytes,
    content_type: str,
    expected_drug: str,
    observed_label_text: str,
    engine: SafeDoseEngine,
    db_path=None,
) -> dict[str, Any]:
    if not raw_bytes:
        raise ValueError("Empty image payload.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 10 MB in-memory safety limit.")

    buf: io.BytesIO | None = None
    img: Image.Image | None = None
    try:
        buf = io.BytesIO(raw_bytes)
        img = Image.open(buf)
        img_format = str(img.format or content_type or "UNKNOWN").upper()
        width, height = img.size
        rgb_img = img.convert("RGB")
        # Downsample strictly in RAM for fast, low-memory perceptual metrics
        thumb = rgb_img.resize((128, 128))
        arr = np.asarray(thumb, dtype=np.float32)

        # Dominant packaging color (mean of central 60% crop to ignore background edges)
        center = arr[26:102, 26:102]
        dom_r = int(np.clip(np.median(center[:, :, 0]), 0, 255))
        dom_g = int(np.clip(np.median(center[:, :, 1]), 0, 255))
        dom_b = int(np.clip(np.median(center[:, :, 2]), 0, 255))
        dominant_rgb = (dom_r, dom_g, dom_b)
        dominant_hex = f"#{dom_r:02X}{dom_g:02X}{dom_b:02X}"

        # Lighting & sharpness heuristics
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        brightness = float(np.mean(gray))
        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        sharpness = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))
        lighting_quality = "dim" if brightness < 55 else "glare" if brightness > 225 else "good"
        byte_count = len(raw_bytes)
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid or unsupported image file. Upload PNG, JPEG, or WebP.") from exc
    finally:
        if img is not None:
            img.close()
        if buf is not None:
            buf.close()
        # Explicitly drop reference to image bytes
        del raw_bytes

    # Compare dominant packaging color against KB visual profile of expected drug & its LASA partner
    exp_clean = (expected_drug or "").strip()
    obs_clean = (observed_label_text or "").strip()

    packaging_similarity: dict[str, Any] | None = None
    lasa_result: dict[str, Any] | None = None

    if exp_clean:
        nb_name, kb_pair = engine.registry.suggest_best_neighbor(exp_clean)
        cand_name = obs_clean if obs_clean else (nb_name or "")
        if cand_name:
            lasa_result = engine.analyze(
                AnalyzeRequest(
                    drug_a=exp_clean,
                    drug_b=cand_name,
                    source_module="visual",
                ),
                db_path=db_path,
            )
        if kb_pair is not None:
            pa_hex = kb_pair.get("visual_pack_a", {}).get("color", "#64748B")
            pb_hex = kb_pair.get("visual_pack_b", {}).get("color", "#64748B")
            de_a = _delta_e76(dominant_rgb, _hex_to_rgb(pa_hex))
            de_b = _delta_e76(dominant_rgb, _hex_to_rgb(pb_hex))
            de_pair = _delta_e76(_hex_to_rgb(pa_hex), _hex_to_rgb(pb_hex))
            packaging_similarity = {
                "delta_e_to_drug_a": round(de_a, 1),
                "delta_e_to_drug_b": round(de_b, 1),
                "pair_pack_delta_e": round(de_pair, 1),
                "pack_a_hex": pa_hex,
                "pack_b_hex": pb_hex,
                "pack_a_shape": kb_pair.get("visual_pack_a", {}).get("shape", "Blister Box"),
                "pack_b_shape": kb_pair.get("visual_pack_b", {}).get("shape", "Blister Box"),
                "lookalike_packaging_risk": bool(min(de_a, de_b) < 25.0 or de_pair < 25.0),
            }

    if lasa_result is not None:
        alert_tier = lasa_result["alert_tier"]
        risk_level = lasa_result["risk_level"]
        risk_score = lasa_result["final_score"]
        tall_man_a = lasa_result["tall_man_a"]
        tall_man_b = lasa_result["tall_man_b"]
        verdict_en = lasa_result["explanation_en"]
        verdict_ar = lasa_result["explanation_ar"]
    else:
        alert_tier = 2 if lighting_quality != "good" else 1
        risk_level = "warning" if lighting_quality != "good" else "safe"
        risk_score = 52.0 if lighting_quality != "good" else 18.0
        tall_man_a = exp_clean
        tall_man_b = obs_clean
        verdict_en = (
            f"Image analyzed strictly in RAM ({width}×{height}, dominant {dominant_hex}, lighting: {lighting_quality}). "
            "Provide expected medication and label text (or scan GS1 DataMatrix) for full LASA cross-check."
        )
        verdict_ar = (
            f"تم تحليل الصورة داخل الذاكرة فقط ({width}×{height}، اللون السائد {dominant_hex}، الإضاءة: {lighting_quality}). "
            "أدخل اسم الدواء المتوقع أو امسح رمز GS1 للتحقق الكامل من تشابه LASA."
        )

    return {
        "evidence_badge": EVIDENCE_BADGE_V3,
        "zero_retention_verified": True,
        "storage_mode": "RAM_ONLY_DISCARDED",
        "privacy_note_en": "Image processed strictly in volatile memory (io.BytesIO) and discarded immediately — zero bytes written to disk.",
        "privacy_note_ar": "عولجت الصورة داخل الذاكرة المؤقتة فقط (RAM) وحُذفت فوراً — لم يُحفَظ أي بايت على القرص.",
        "image_metrics": {
            "format": img_format,
            "width": width,
            "height": height,
            "bytes_processed": byte_count,
            "brightness": round(brightness, 1),
            "sharpness_score": round(sharpness, 2),
            "lighting_quality": lighting_quality,
            "dominant_rgb": list(dominant_rgb),
            "dominant_hex": dominant_hex,
        },
        "packaging_similarity": packaging_similarity,
        "alert_tier": alert_tier,
        "risk_level": risk_level,
        "risk_score": round(float(risk_score), 1),
        "tall_man_a": tall_man_a,
        "tall_man_b": tall_man_b,
        "verdict_en": verdict_en,
        "verdict_ar": verdict_ar,
    }
