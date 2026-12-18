"""Optional, on-demand English OCR, separate from the DIP evaluation."""

import re
import threading
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .english import WORD, decode_english, dictionary, tidy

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


def read_line(img, scale=1.0):
    with lock:
        session, chars = engine()
    width = int(np.clip(round(48 * scale * img.shape[1] / img.shape[0]), 8, 1536))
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
    draft = decode_english(pred, chars) if text else ""
    # Preserve numbers and avoid aggressive changes to unusual strings.
    if (
        len(draft) < 0.78 * len(text)
        or re.findall(r"\d+", text) != re.findall(r"\d+", draft)
        or any(len(w) > 21 for w in WORD.findall(draft))
    ):
        draft = text
    return text, score, draft


def rank(reading):
    raw, score, text = reading
    if not text:
        return -1
    tokens = WORD.findall(text)
    unknown = sum(len(w) for w in tokens if len(w) > 1 and w not in dictionary())
    if text.count("(") != text.count(")"):
        score -= 0.10
    if re.search(r"[a-zA-Z]\d|[a-z]{3}[A-Z]", text):
        score -= 0.03
    return (
        score
        - 0.45 * unknown / max(1, len(text))
        - 0.2 * abs(len(text) - len(raw)) / max(1, len(raw))
    )


def recognize(stages, stats, regions):
    """Read each row from the grayscale page, not the blue boxes or grouped blobs."""
    from .pipeline import rotate

    if not regions:
        raise ValueError(
            "No writing lines found. Try Auto or a closer photo of the writing."
        )
    if len(regions) > 100:
        raise ValueError("Over 100 regions found. Try Auto or crop to a single column.")
    gray = rotate(
        stages["gray"], stats["rotation"], shear=stats["layout"].get("shear", False)
    )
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
        dense = "ink_cutoff" in layout and 0.68 * pitch <= rh <= 1.2 * pitch
        if dense:
            # Retain ascenders and descenders in densely ruled notes.
            border = max(3, round(0.2 * pitch))
            left, right = max(left, x - border), min(right, x + rw + border)
            top = max(0, round(y + rh / 2 - 0.52 * pitch))
            bottom = min(h, round(y + rh / 2 + 0.52 * pitch))
        crop = gray[top:bottom, left:right]
        if crop.size == 0:
            lines.append(
                {"line": line_no, "text": "", "raw": "", "review": True, "edge": True}
            )
            continue
        reading = read_line(crop)
        if reading[1] < 0.94:
            if dense:
                top = max(0, round(y + rh / 2 - 0.495 * pitch))
                bottom = min(h, round(y + rh / 2 + 0.495 * pitch))
                alt = read_line(enhanced[top:bottom, left:right], 0.95)
            else:
                alt = read_line(enhanced[top:bottom, left:right])
            if rank(alt) > rank(reading) + 0.012 and len(alt[0]) >= 0.80 * len(
                reading[0]
            ):
                reading = alt
        raw, score, draft = reading
        edge = min(x, w - x - rw) <= max(2, round(0.006 * w))
        lines.append(
            {
                "line": line_no,
                "text": draft,
                "raw": raw,
                "review": score < 0.94 or not draft,
                "edge": edge,
            }
        )
    return tidy(lines)
