"""Page-specific settings and single-column row segmentation.

No labels or sample names are used. Find the ruling, margins and text scale
from the current page. Keep the controlled benchmark path independent.
"""

import itertools
from dataclasses import replace

import cv2 as cv
import numpy as np


def _runs(flag):
    bounds = np.flatnonzero(np.diff(np.r_[False, flag, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in bounds.reshape(-1, 2)]


def settings_for(gray, s):
    """Estimate noise from high-frequency residuals and contrast from the page interior."""
    h, w = gray.shape
    inset = gray[h // 15 : h - h // 15, w // 10 : w - w // 10]
    residual = cv.absdiff(inset, cv.medianBlur(inset, 3))
    noise = float(np.percentile(residual, 70))
    impulse = float((residual > 85).mean())
    bright, dark = np.percentile(inset, [90, 2])
    faint = bright - dark < 85
    window = int(np.clip(round(min(h, w) * 0.055), 21, 99)) | 1
    # Median filtering removes isolated spikes, but on small pages may erase thin pen marks.
    method = "median" if impulse > 0.012 or noise > 5 else "none"
    if min(h, w) < 600 and noise < 5:
        method = "none"
    offset = int(np.clip((9 if faint else 15) + noise * 1.3, 9, 34))
    if faint:
        # Resampling a noisy scan smooths high frequencies but leaves mottled paper.
        # Estimate that variation in the quieter tiles, away from most pen strokes.
        rows, cols = (n // 12 for n in inset.shape)
        tiles = inset[: 12 * rows, : 12 * cols].reshape(rows, 12, cols, 12)
        variation = float(np.percentile(tiles.std(axis=(1, 3)), 20))
        if variation > 2.5 and noise >= 1:
            method = "median"
            offset = max(offset, min(24, round(6 * variation)))
    return replace(
        s,
        denoise=method,
        kernel=3,
        window=window,
        offset=offset,
        threshold="local",
        illumination=True,
        clip=1.0 if noise > 4 else 1.5,
        opening=1,
        deskew="projection",
        join=int(np.clip(w * 0.047, 9, 89)) | 1,
        min_area=int(np.clip(round(h * w / 155000), 2, 30)),
    )


def ruled_angle(gray):
    """Use multiple long near-horizontal segments to estimate notebook tilt."""
    scale = min(1.0, 850 / max(gray.shape))
    im = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    h, w = im.shape
    mask = cv.adaptiveThreshold(
        im, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 14
    )
    lines = cv.HoughLinesP(
        mask,
        1,
        np.pi / 720,
        threshold=max(22, int(0.27 * w)),
        minLineLength=int(0.44 * w),
        maxLineGap=max(3, int(0.01 * w)),
    )
    if lines is None:
        return None
    x, y, u, v = lines.reshape(-1, 4).astype(float).T
    a = np.degrees(np.arctan2(v - y, u - x))
    ok = (np.abs(a) < 12) & (u - x > 0.44 * w)
    if ok.sum() < 4:
        return None
    angle = float(np.median(a[ok]))
    good = ok & (np.abs(a - angle) < 1.3)
    offsets = np.rint(
        (y[good] - np.tan(np.radians(angle)) * x[good]) / max(h * 0.01, 3)
    )
    if len(np.unique(offsets)) < 4:
        return None
    return round(angle, 2) if abs(angle) > 0.12 else 0.0


def _margin(gray, mask):
    # Cut only at unusually dark, dense edge bands, e.g. spiral binding or a table edge.
    _h, w = gray.shape
    dark = gray < 0.65 * float(np.percentile(gray, 80))
    density = np.maximum(dark.mean(axis=0), (mask > 0).mean(axis=0))
    edge = max(2, round(w * 0.125))

    def trim(d):
        spans = _runs(d[:edge] > 0.22)
        cuts = [
            b
            for a, b in spans
            if a < 0.09 * w and b - a >= max(2, 0.008 * w) and b < edge
        ]
        return min(edge, max(cuts) + max(2, int(w * 0.009))) if cuts else 0

    return trim(density), trim(density[::-1])


def find_ruling(mask):
    h, w = mask.shape
    # A long horizontal opening suppresses text. A vertical tolerance covers slight curvature.
    tol = max(1, round(h / 900))
    spread = cv.dilate(mask, np.ones((2 * tol + 1, 1), np.uint8))
    runs = cv.morphologyEx(
        spread, cv.MORPH_OPEN, np.ones((1, max(24, int(w * 0.19))), np.uint8)
    )
    ys = [
        round((a + b - 1) / 2)
        for a, b in _runs((runs > 0).mean(axis=1) > 0.30)
        if b - a < max(7, h * 0.015)
    ]
    if len(ys) < 3:
        return [], 0
    gaps = np.diff(ys)
    plausible = gaps[(gaps > max(7, h * 0.009)) & (gaps < h * 0.19)]
    if len(plausible) < 2:
        return [], 0
    pitch = round(np.median(plausible))
    consistent = np.abs(gaps - pitch) < max(3, 0.22 * pitch)
    if consistent.sum() < max(2, 0.45 * len(gaps)):
        return [], 0
    good = [
        y
        for i, y in enumerate(ys)
        if (i and consistent[i - 1]) or (i < len(gaps) and consistent[i])
    ]
    return good, pitch


def separate_ink(corrected, local):
    """Look for a darker ink layer on a page with independently detected rules."""
    # A long guide connected to a vertical margin can make a single component
    # out of entire paragraphs. Separate the two tones before labelling.
    cutoff, dark = cv.threshold(
        corrected, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU
    )
    strong = cv.bitwise_and(dark, local)
    retained = cv.countNonZero(strong) / max(1, cv.countNonZero(local))
    if not 0.08 < retained < 0.85:
        return None
    return strong, int(cutoff)


def suppress_rules(mask, good):
    h, w = mask.shape
    tol = max(1, round(h / 900))
    # Only subtract persistent horizontal ink. Protect pen strokes crossing the rule.
    horizontal = cv.morphologyEx(
        mask, cv.MORPH_OPEN, np.ones((1, max(16, round(w * 0.065))), np.uint8)
    )
    band = np.zeros_like(mask)
    for y in good:
        band[max(0, y - 3 * tol) : y + 3 * tol + 1] = 255
    rules = cv.bitwise_and(band, cv.dilate(horizontal, np.ones((tol + 1, 1), np.uint8)))
    clean = cv.bitwise_and(mask, cv.bitwise_not(rules))
    # Restore short vertical crossings while leaving the rest of the rule blank.
    healed = cv.morphologyEx(clean, cv.MORPH_CLOSE, np.ones((2 * tol + 3, 1), np.uint8))
    return cv.bitwise_and(healed, mask)


def _bands(mask, pitch):
    """Separate lines at valleys of the row projection, including short last lines."""
    h, w = mask.shape
    rows = (mask > 0).sum(axis=1).astype(np.float32)
    if not rows.any():
        return []
    sigma = max(0.7, pitch * 0.064)
    signal = cv.GaussianBlur(rows[:, None], (1, 0), sigma).ravel()
    peaks = np.flatnonzero(
        (signal >= np.roll(signal, 1))
        & (signal > np.roll(signal, -1))
        & (signal > max(3.0, w * 0.012, 0.045 * signal.max()))
    )
    chosen = []
    for i in peaks[np.argsort(-signal[peaks])]:
        if all(abs(i - other) >= pitch * 0.61 for other in chosen):
            chosen.append(int(i))
    chosen.sort()
    if not chosen:
        return []
    cuts = [0]
    for a, b in itertools.pairwise(chosen):
        valley = a + int(np.argmin(signal[a : b + 1]))
        if signal[valley] > 0.65 * min(signal[a], signal[b]):
            continue
        cuts.append(valley)
    cuts.append(h)
    return list(itertools.pairwise(cuts))


def line_regions(ink, gray, s, guides, *, isolated=False):
    h, w = ink.shape
    left, right = _margin(gray, ink)
    work = ink.copy()
    work[:, :left] = 0
    if right:
        work[:, w - right :] = 0
    rules, pitch = guides
    if pitch and not isolated:
        work = suppress_rules(work, rules)
    if s.opening > 1:
        work = cv.morphologyEx(
            work,
            cv.MORPH_OPEN,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (s.opening, s.opening)),
        )
    _, labels, stats, _ = cv.connectedComponentsWithStats(work, connectivity=8)
    xs, _ys, widths, heights, areas = stats.T
    # Reject long frame fragments and very thin ruling remnants.
    keep = (areas >= s.min_area) & (heights < 0.7 * h) & (widths < 0.98 * w)
    keep &= ~((widths > 0.10 * w) & (widths > 13 * heights))
    keep &= ~(((xs < 0.02 * w) | (xs + widths > 0.98 * w)) & (heights > 0.07 * h))
    keep[0] = False
    clean = keep[labels].astype(np.uint8) * 255
    ruled = bool(pitch)
    if not pitch:
        useful = heights[keep & (heights > max(2, h * 0.006)) & (heights < h * 0.19)]
        typical = float(np.percentile(useful, 65)) if len(useful) else 0.025 * h
        pitch = max(8, int(1.5 * typical))
    bands = _bands(clean, pitch)
    groups = np.zeros_like(clean)
    regions = []
    for lo, hi in bands:
        # Strong rows pick the text body. Trim outliers, including leftover page specks.
        roi = clean[lo:hi]
        counts = (roi > 0).sum(axis=1)
        major = np.flatnonzero(counts >= max(3.0, counts.max() * 0.075))
        if ruled and len(major) and major[-1] - major[0] > 1.4 * pitch:
            major = major[np.abs(major - counts.argmax()) < 0.75 * pitch]
        if not len(major):
            continue
        pad = max(1, round(0.08 * pitch))
        top = max(lo, lo + int(major[0]) - pad)
        bottom = min(hi, lo + int(major[-1]) + pad + 1)
        body = clean[top:bottom]
        cols = (body > 0).sum(axis=0)
        # Ignore isolated streaks at a row's ends without dropping dots within the text.
        strong = cols >= max(2, round(0.07 * pitch))
        if ruled:
            radius = max(2, round(0.22 * pitch))
            edge = min(round(0.18 * pitch), len(body) // 4)
            core = (body[edge : len(body) - edge] > 0).sum(axis=0)
            support = np.convolve(core, np.ones(min(w, 2 * radius + 1)), mode="same")
            strong &= support >= max(5, 0.022 * pitch * pitch)
        strong = np.flatnonzero(strong)
        if not len(strong):
            continue
        x0 = max(0, int(strong[0]) - 1)
        x1 = min(w, int(strong[-1]) + 2)
        y, x = np.where(body[:, x0:x1])
        if len(x) < max(12, s.min_area, 0.003 * w * pitch):
            continue
        y0, y1 = top + int(y.min()), top + int(y.max()) + 1
        width, height = x1 - x0, y1 - y0
        if width < max(0.026 * w, 5) or height < max(3, 0.20 * pitch):
            continue
        if ruled and height < 0.28 * pitch:
            continue
        if ruled and min(y0, h - y1) < 0.08 * pitch and height < 0.46 * pitch:
            continue
        if ruled and (counts > 0.024 * w).sum() < max(2, 0.12 * pitch):
            continue
        ids = np.unique(labels[y0:y1, x0:x1])
        area = len(x)
        regions.append(
            {
                "x": x0,
                "y": y0,
                "width": width,
                "height": height,
                "area": area,
                "density": round(area / (width * height), 4),
                "components": int(keep[ids].sum()),
            }
        )
        group = cv.morphologyEx(body, cv.MORPH_CLOSE, np.ones((1, s.join), np.uint8))
        groups[top:bottom] = cv.dilate(
            group, np.ones((max(1, int(0.13 * pitch)), 3), np.uint8)
        )
    info = {"rules": len(rules), "pitch": pitch, "left_trim": left, "right_trim": right}
    return clean, groups, regions, int(keep.sum()), info
