"""Optional, on-demand English OCR, separate from the DIP evaluation."""

import threading
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "en_PP-OCRv5_rec_mobile.onnx"
lock = threading.Lock()


@lru_cache(maxsize=1)
def engine():
    import onnxruntime as ort

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(MODEL), sess_options=options, providers=["CPUExecutionProvider"]
    )
    chars = (
        [""]
        + session.get_modelmeta().custom_metadata_map["character"].rstrip().split("\n")
        + [" "]
    )
    if len(chars) != session.get_outputs()[0].shape[-1]:
        raise ValueError("Model alphabet mismatch.")
    return session, chars


def read_line(img):
    with lock:
        session, chars = engine()
    width = int(np.clip(round(48 * img.shape[1] / img.shape[0]), 8, 1536))
    resized = cv.resize(img, (width, 48), interpolation=cv.INTER_LINEAR)
    normalized = (resized.astype(np.float32) - 127.5) / 127.5
    batch = np.zeros((1, 3, 48, max(320, width)), dtype=np.float32)
    batch[0, :, :, :width] = normalized
    pred = session.run(None, {"x": batch})[0][0]
    # CTC emits repeated labels. Keep the first, then drop blank separators.
    ids = pred.argmax(axis=1)
    keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
    text = "".join(chars[i] for i in ids[keep]).strip()
    score = float(pred.max(axis=1)[keep].mean()) if keep.any() else 0.0
    return text, score


def recognize(stages, stats, regions):
    """Read each row from the grayscale page, not the blue boxes or grouped blobs."""
    from .pipeline import rotate

    if not regions:
        raise ValueError(
            "No writing lines found. Try Auto or a closer photo of the writing."
        )
    if len(regions) > 100:
        raise ValueError("Over 100 regions found. Try Auto or crop to a single column.")
    gray = rotate(stages["gray"], stats["rotation"])
    enhanced = stages["deskewed"]
    h, w = gray.shape
    layout = stats["layout"]
    pitch = layout.get("pitch", 0)
    if layout.get("rules"):
        # Estimate the paper along each row. This reduces long printed rules
        # without forcing recognizer inputs into a hard binary mask.
        kernel = np.ones((1, max(9, pitch | 1)), np.uint8)
        paper = cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel)
        enhanced = gray
        gray = cv.divide(gray, np.maximum(paper, 1), scale=240)
    lines = []
    for line_no, r in enumerate(regions, 1):
        x, y, rw, rh = (r[key] for key in ("x", "y", "width", "height"))
        pad = max(2, round(0.12 * rh))
        left = max(0, layout.get("left_trim", 0), x - pad * 3)
        right = min(w - layout.get("right_trim", 0), x + rw + pad * 3)
        top = max(0, y - pad)
        bottom = min(h, y + rh + pad)
        if pitch and layout.get("rules") and rh <= pitch:
            # Small padding keeps descenders, while excluding most adjacent text.
            top = max(0, round(y + 0.5 * rh - 0.47 * pitch))
            bottom = min(h, round(y + 0.5 * rh + 0.53 * pitch))
        crop = gray[top:bottom, left:right]
        if crop.size == 0:
            continue
        text, score = read_line(crop)
        uncertain = score < 0.94 or not text
        if uncertain:
            alt, conf = read_line(enhanced[top:bottom, left:right])
            if alt and (not text or conf > score):
                text, score = alt, conf
        lines.append({"line": line_no, "text": text, "review": uncertain})
    return lines
