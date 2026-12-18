"""InkLab: transparent, local processing of dark handwriting on light paper."""

import time
from dataclasses import asdict, dataclass, fields

import cv2 as cv
import numpy as np

from .adaptive import find_ruling, line_regions, ruled_angle, separate_ink, settings_for

cv.setNumThreads(1)


@dataclass(frozen=True)
class Settings:
    denoise: str = "median"
    kernel: int = 3
    illumination: bool = True
    clip: float = 1.5
    deskew: str = "projection"
    threshold: str = "local"
    window: int = 41
    offset: int = 22
    cutoff: int = 150
    opening: int = 1
    join: int = 45
    min_area: int = 14

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or set(values) - {f.name for f in fields(cls)}:
            raise ValueError("Unknown settings.")
        s = cls(**values)
        for key, allowed in {
            "denoise": ("none", "gaussian", "median", "bilateral"),
            "deskew": ("none", "hough", "projection"),
            "threshold": ("local", "otsu", "global"),
        }.items():
            if getattr(s, key) not in allowed:
                raise ValueError("Invalid " + key)
        if (
            type(s.illumination) is not bool
            or type(s.clip) not in (int, float)
            or not 0 <= s.clip <= 5
        ):
            raise ValueError("Check the lighting settings.")
        for key, bounds in {
            "kernel": (3, 9, 2),
            "window": (11, 101, 2),
            "offset": (0, 50, 1),
            "cutoff": (1, 254, 1),
            "opening": (1, 5, 2),
            "join": (3, 91, 2),
            "min_area": (1, 120, 1),
        }.items():
            n = getattr(s, key)
            lo, hi, step = bounds
            if type(n) is not int or n not in range(lo, hi + 1, step):
                raise ValueError("Check " + key)
        return s


def denoise(gray, method, k):
    if method == "gaussian":
        return cv.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        return cv.medianBlur(gray, k)
    if method == "bilateral":
        return cv.bilateralFilter(gray, k, 40, 5)
    return gray.copy()


def normalize_light(gray):
    """Close narrow dark strokes, then divide out the smooth paper illumination."""
    k = max(21, int(min(gray.shape) * 0.055) | 1)
    paper = cv.morphologyEx(
        gray, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (k, k))
    )
    background = cv.GaussianBlur(paper, (k, k), 0).astype(np.float32)
    corrected = gray.astype(np.float32) * 245 / np.maximum(background, 10)
    return np.clip(np.rint(corrected), 0, 255).astype(np.uint8)


def local_ink(gray, window, offset):
    """Integral-image mean with a reflected halo. Ink is white in every mask."""
    r = window // 2
    padded = cv.copyMakeBorder(gray, r, r, r, r, cv.BORDER_REFLECT_101)
    sums = cv.integral(padded, sdepth=cv.CV_64F)
    w = window
    area = sums[w:, w:] - sums[w:, :-w] - sums[:-w, w:] + sums[:-w, :-w]
    return np.where(gray < (area / (w * w) - offset), 255, 0).astype(np.uint8)


def binarize(gray, s):
    if s.threshold == "local":
        return local_ink(gray, s.window, s.offset)
    flags = cv.THRESH_BINARY_INV
    if s.threshold == "otsu":
        flags |= cv.THRESH_OTSU
    return cv.threshold(gray, s.cutoff, 255, flags)[1]


def rotation(shape, angle):
    h, w = shape[:2]
    return cv.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)


def rotate(img, angle, mask=False, *, shear=False):
    if not angle:
        return img.copy()
    h, w = img.shape[:2]
    transform = rotation(img.shape, angle)
    if shear:
        # A vertical shear levels the rows while retaining text at the side edges.
        slope = np.tan(np.radians(angle))
        transform = np.array([[1.0, 0.0, 0.0], [-slope, 1.0, slope * w / 2]])
    return cv.warpAffine(
        img,
        transform,
        (w, h),
        flags=cv.INTER_NEAREST if mask else cv.INTER_LINEAR,
        borderValue=0 if mask else 245,
    )


def estimate_angle(ink, method):
    """Return a corrective rotation. Score how concentrated the row counts are."""
    if method == "none" or cv.countNonZero(ink) < 50:
        return 0.0
    h, w = ink.shape
    scale = min(1, 500 / max(h, w))
    small = cv.resize(ink, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if method == "hough":
        lines = cv.HoughLinesP(
            cv.morphologyEx(small, cv.MORPH_CLOSE, np.ones((2, 13), np.uint8)),
            1,
            np.pi / 360,
            50,
            minLineLength=small.shape[1] // 4,
            maxLineGap=16,
        )
        if lines is None:
            return 0.0
        x, y, u, v = lines.reshape(-1, 4).astype(float).T
        angles = np.degrees(np.arctan2(v - y, u - x))
        valid = angles[np.abs(angles) <= 12]
        return round(float(np.median(valid)), 2) if len(valid) else 0.0

    def score(a):
        rows = rotate(small, a, True).sum(axis=1, dtype=np.float64)
        return np.dot(rows, rows)

    best = max(range(-12, 13), key=score)
    fine = [v / 4 for v in range(4 * best - 3, 4 * best + 4) if abs(v) <= 48]
    optimum = max(fine, key=score)
    return float(optimum) if score(optimum) > score(0) * 1.003 else 0.0


def components(mask, s):
    """Filter small components without erasing narrow strokes by default."""
    if s.opening > 1:
        elem = cv.getStructuringElement(cv.MORPH_ELLIPSE, (s.opening,) * 2)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, elem)
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv.CC_STAT_AREA] >= s.min_area
    keep[0] = False
    clean = np.uint8(keep[labels]) * 255
    # Expand strokes vertically before horizontal closing to connect slanted words.
    tall = cv.dilate(clean, np.ones((15, 3), np.uint8))
    joined = cv.morphologyEx(tall, cv.MORPH_CLOSE, np.ones((3, s.join), np.uint8))
    groups = cv.dilate(joined, np.ones((7, 5), np.uint8))
    contours, _ = cv.findContours(groups, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    regions = []
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        if w < max(10, mask.shape[1] * 0.02) or h < 6:
            continue
        yy, xx = np.where(clean[y : y + h, x : x + w])
        if len(xx) < max(20, s.min_area):
            continue
        x0, y0, x1, y1 = (
            int(x + xx.min()),
            int(y + yy.min()),
            int(x + xx.max() + 1),
            int(y + yy.max() + 1),
        )
        roi = labels[y0:y1, x0:x1]
        width, height = x1 - x0, y1 - y0
        area = int(cv.countNonZero(clean[y0:y1, x0:x1]))
        ids = np.unique(roi)
        regions.append(
            dict(
                x=x0,
                y=y0,
                width=width,
                height=height,
                area=area,
                density=round(area / (width * height), 4),
                components=int(keep[ids].sum()),
            )
        )
    regions.sort(key=lambda box: (box["y"], box["x"]))
    return clean, groups, regions, int(keep.sum())


def overlay(gray, regions, compact=False):
    img = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    color = (214, 74, 45)
    for i, r in enumerate(regions, 1):
        if compact:
            x, y = r["x"], r["y"]
            scale = min(0.55, max(0.32, r["height"] / 65))
            cv.rectangle(
                img,
                (x, y),
                (x + r["width"] - 1, y + r["height"] - 1),
                color,
                1,
                cv.LINE_AA,
            )
            t = str(i)
            (tw, th), base = cv.getTextSize(t, cv.FONT_HERSHEY_SIMPLEX, scale, 1)
            if x >= tw + 6:
                cv.rectangle(img, (x - tw - 6, y), (x, y + th + base + 3), color, -1)
                cv.putText(
                    img,
                    t,
                    (x - tw - 3, y + th + 1),
                    cv.FONT_HERSHEY_SIMPLEX,
                    scale,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA,
                )
            continue
        x, y = r["x"] - 4, r["y"] - 4
        cv.rectangle(
            img, (x, y), (x + r["width"] + 7, y + r["height"] + 7), color, 2, cv.LINE_AA
        )
        if len(regions) <= 90:
            t = str(i)
            tw = cv.getTextSize(t, cv.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0] + 10
            left = max(0, x - tw)
            cv.rectangle(img, (left, y), (left + tw, y + 21), color, -1)
            cv.putText(
                img,
                t,
                (left + 5, y + 15),
                cv.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
    return img


def isolate_writing(corrected, raw_mask, angle, guides, s):
    """Use a second threshold only if it removes periodic notebook lines."""
    if not guides[1] or not s.illumination or s.threshold != "local":
        return None, None
    candidate = separate_ink(corrected, raw_mask)
    if candidate is None:
        return None, None
    strong, cutoff = candidate
    if find_ruling(rotate(strong, angle, True))[1]:
        # Equally dark rules still need geometric removal.
        return None, None
    return strong, cutoff


def process(image, s=Settings(), mode="classic"):
    start = time.perf_counter()
    if max(image.shape[:2]) > 1600:
        f = 1600 / max(image.shape[:2])
        image = cv.resize(image, None, fx=f, fy=f, interpolation=cv.INTER_AREA)
    if min(image.shape[:2]) < 64:
        raise ValueError("Use a page at least 64 pixels wide and tall after scaling.")
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if mode not in ("classic", "auto", "rows"):
        raise ValueError("Unknown segmentation mode.")
    if mode == "auto":
        s = settings_for(gray, s)
    filtered = denoise(gray, s.denoise, s.kernel)
    corrected = normalize_light(filtered) if s.illumination else filtered
    enhanced = cv.createCLAHE(s.clip, (8, 8)).apply(corrected) if s.clip else corrected
    raw_mask = binarize(enhanced, s)
    angle = (
        ruled_angle(gray) if mode != "classic" and s.deskew == "projection" else None
    )
    if angle is None:
        angle = estimate_angle(raw_mask, s.deskew)
    straight = rotate(enhanced, angle)
    ink = rotate(raw_mask, angle, True)
    info = {}
    if mode == "classic":
        clean, groups, regions, count = components(ink, s)
    else:
        guides = find_ruling(ink)
        isolated, cutoff = isolate_writing(corrected, raw_mask, angle, guides, s)
        shear = False
        if isolated is not None and s.deskew == "projection":
            text_angle = estimate_angle(isolated, "projection")
            # A tilted camera can give the empty rules and text different slopes.
            if 0.5 <= abs(text_angle - angle) <= 4:
                shear = True
                angle = text_angle
                straight = rotate(enhanced, angle, shear=True)
                ink = rotate(raw_mask, angle, True, shear=True)
        strokes = (
            ink if isolated is None else rotate(isolated, angle, True, shear=shear)
        )
        clean, groups, regions, count, info = line_regions(
            strokes, straight, s, guides, isolated=isolated is not None
        )
        if isolated is not None:
            info.update(ink_cutoff=cutoff, shear=shear)
    stages = dict(
        input=image,
        gray=gray,
        filtered=filtered,
        corrected=corrected,
        enhanced=enhanced,
        deskewed=straight,
        binary=ink,
        mask=clean,
        grouped=groups,
        regions=overlay(straight, regions, compact=mode != "classic"),
    )
    stats = dict(
        rotation=angle,
        mode=mode,
        layout=info,
        components=count,
        lines=len(regions),
        settings=asdict(s),
        width=gray.shape[1],
        height=gray.shape[0],
        brightness=round(float(gray.mean()), 1),
        sharpness=round(float(cv.Laplacian(gray, cv.CV_64F).var()), 1),
        ink_pct=round(100 * cv.countNonZero(clean) / clean.size, 2),
    )
    stats["ms"] = round(1000 * (time.perf_counter() - start), 2)
    return stages, stats, regions
