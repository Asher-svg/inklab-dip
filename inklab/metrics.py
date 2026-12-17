"""Reference metrics, evaluated only on annotated pages."""

import math

import cv2 as cv
import numpy as np

from .data import line_boxes, reference
from .pipeline import rotate


def quality(a, b):
    x, y = a.astype(np.float32), b.astype(np.float32)
    mse = float(np.mean((x - y) ** 2, dtype=np.float64))
    psnr = 10 * math.log10(255**2 / mse) if mse else None

    def smooth(z):
        return cv.GaussianBlur(z, (11, 11), 1.5)

    u, v = smooth(x), smooth(y)
    cov = smooth(x * y) - u * v
    var = smooth(x * x) - u * u + smooth(y * y) - v * v
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * u * v + c1) * (2 * cov + c2)) / ((u * u + v * v + c1) * (var + c2))
    return dict(mse=mse, psnr=psnr, ssim=float(ssim.mean()))


def scores(tp, predicted, truth):
    return dict(
        precision=tp / predicted if predicted else 0,
        recall=tp / truth if truth else 0,
        f1=2 * tp / (predicted + truth) if predicted + truth else 1,
    )


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (total - overlap) if total else 0.0


def match_lines(truth, regions):
    pred = [
        [r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"]] for r in regions
    ]
    pairs = [
        (box_iou(t, p), i, j) for i, t in enumerate(truth) for j, p in enumerate(pred)
    ]
    actual, assigned = set(), set()
    for iou, i, j in sorted(pairs, reverse=True):
        if iou >= 0.5 and i not in actual and j not in assigned:
            actual.add(i)
            assigned.add(j)
    return scores(len(assigned), len(pred), len(truth))


def evaluate(entry, stages, stats, regions):
    ref = reference(entry)
    # Photometric comparison before CLAHE and deskew, at identical coordinates.
    result = quality(ref, stages["corrected"])
    theta = stats["rotation"]
    target = rotate(np.uint8(ref < 150) * 255, theta, True) > 0
    mask = stages["mask"] > 0
    pixel = scores(int((mask & target).sum()), int(mask.sum()), int(target.sum()))
    lines = match_lines(line_boxes(entry, theta), regions)
    result.update(lines, ink_f1=pixel["f1"], angle_error=abs(theta + entry["angle"]))
    return {k: round(v, 5) if v is not None else None for k, v in result.items()}
