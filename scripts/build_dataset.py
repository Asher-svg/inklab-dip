"""Reconstruct the benchmark from an extracted ClozeFormHandwriting v1.0 directory."""

import hashlib
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from inklab.data import DATA
from inklab.pipeline import rotate

CONDITIONS = ["shadow", "blur", "noise", "faint"]


def make_sheet(items, root, rng):
    page = np.full((920, 720), 245, np.uint8)
    boxes = []
    for row in range(8):
        y = 80 + 106 * row + rng.integers(-5, 6)
        x = int(rng.integers(52, 104))
        for item in items[3 * row : 3 * row + 3]:
            raw = (root / item["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Source mismatch: " + item["path"])
            word = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
            h, w = word.shape
            scale = min(60 / h, 161 / w)
            resized = cv.resize(
                word, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )
            ink = np.uint8(245 - (255 - resized).astype(float) * 0.84)
            top = int(y + rng.integers(-5, 6) - ink.shape[0] // 2)
            page[top : top + ink.shape[0], x : x + ink.shape[1]] = ink
            x += ink.shape[1] + int(rng.integers(15, 31))
        roi = page[y - 44 : y + 44]
        bx, by, bw, bh = cv.boundingRect(np.uint8(roi < 150))
        boxes.append([bx, int(by + y - 44), bw, bh])
    return page, boxes


def capture(clean, case, rng):
    y, x = np.mgrid[0:920, 0:720]
    img = clean.astype(np.float32)
    sigma = 4
    if case == "shadow":
        shade = 0.97 - 0.54 * np.exp(-(((x - 0.35 * y - 80) / 205) ** 2))
        img *= shade
    elif case == "blur":
        kernel = np.eye(7, dtype=np.float32) / 7
        img = cv.filter2D(img, -1, kernel)
    elif case == "noise":
        salt = rng.random(img.shape)
        img[salt < 0.012] = 0
        img[salt > 0.988] = 255
        sigma = 10
    elif case == "faint":
        img = 238 - (245 - img) * 0.27
        sigma = 6
    return np.clip(np.rint(img + rng.normal(0, sigma, img.shape)), 0, 255).astype(
        np.uint8
    )


def build(root):
    sources = json.loads((DATA / "sources.json").read_text())
    rng = np.random.default_rng(444)
    entries = []
    for layout in range(8):
        code = f"S{layout + 1:02d}"
        items = sources[layout * 24 : (layout + 1) * 24]
        page, boxes = make_sheet(items, root, rng)
        visual = json.loads((DATA / "visual_boxes.json").read_text())
        if code in visual:
            boxes = visual[code]
        cv.imwrite(str(DATA / "reference" / (code + ".png")), page)
        for j, case in enumerate(CONDITIONS):
            angle = round(float(rng.uniform(1.5, 6.5)) * (-1) ** (layout + j), 2)
            img = capture(rotate(page, angle), case, rng)
            ident = code + "-" + case
            cv.imwrite(
                str(DATA / "pages" / (ident + ".jpg")),
                img,
                [cv.IMWRITE_JPEG_QUALITY, 94],
            )
            entries.append(
                dict(
                    id=ident,
                    layout=code,
                    condition=case,
                    split="dev" if layout < 2 else "test",
                    angle=angle,
                    boxes=boxes,
                    source_offset=layout * 24,
                )
            )
    (DATA / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
