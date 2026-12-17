"""Read bundled samples. Recreate the reference in the input coordinate system."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .pipeline import rotate, rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def records():
    return json.loads((DATA / "manifest.json").read_text())


def sample(entry):
    return cv.imread(str(DATA / "pages" / (entry["id"] + ".jpg")), cv.IMREAD_GRAYSCALE)


def reference(entry):
    img = cv.imread(
        str(DATA / "reference" / (entry["layout"] + ".png")), cv.IMREAD_GRAYSCALE
    )
    return rotate(img, entry["angle"])


def line_boxes(entry, correction):
    # Map original annotations to the final deskewed coordinate frame.
    a = entry["angle"] + correction
    matrix = rotation((920, 720), a)
    result = []
    for x, y, w, h in entry["boxes"]:
        corners = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        warped = cv.transform(corners[None], matrix)[0]
        result.append([*warped.min(axis=0).tolist(), *warped.max(axis=0).tolist()])
    return result
