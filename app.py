"""Local UI. Uploads are decoded in memory and never written to disk."""

import base64
import io
import json
import threading
from contextlib import closing

import cv2 as cv
import numpy as np
import pypdfium2 as pdfium
from flask import Flask, Request, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps
from werkzeug.exceptions import RequestEntityTooLarge

from inklab.data import ROOT, records, sample
from inklab.metrics import evaluate
from inklab.pipeline import Settings, process


class MemoryRequest(Request):
    def _get_file_stream(self, *args, **kwargs):
        return io.BytesIO()


app = Flask(__name__)
app.request_class = MemoryRequest
app.config.update(
    MAX_CONTENT_LENGTH=17 * 1024 * 1024,
    TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
)
SAMPLES = {e["id"]: e for e in records()}
pdf_lock = threading.Lock()


def decode(raw, page):
    if not raw or len(raw) > 16 * 1024 * 1024:
        raise ValueError("Choose a nonempty file up to 16 MB.")
    if raw.startswith(b"%PDF-"):
        # PDFium requires serial access. Bound the raster size, even on poster pages.
        with pdf_lock, pdfium.PdfDocument(raw) as doc:
            count = len(doc)
            if not 1 <= page <= count:
                raise ValueError(f"Choose a page between 1 and {count}.")
            with closing(doc[page - 1]) as pg:
                longest = max(pg.get_size())
                if longest <= 0:
                    raise ValueError("This PDF page has no visible content.")
                bitmap = pg.render(scale=min(2.5, 1600 / longest))
                try:
                    return cv.cvtColor(
                        np.asarray(bitmap.to_pil().convert("RGB")), cv.COLOR_RGB2BGR
                    ), count
                finally:
                    bitmap.close()
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 24000000:
            raise ValueError("Use an image below 24 megapixels.")
        img = ImageOps.exif_transpose(im)
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, "white")
            img.paste(rgba, mask=rgba.getchannel("A"))
        return cv.cvtColor(np.asarray(img.convert("RGB")), cv.COLOR_RGB2BGR), 1


def encode(img):
    ok, buf = cv.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode the image.")
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


@app.get("/")
def home():
    return render_template("index.html", samples=list(SAMPLES.values()))


@app.get("/results/<name>")
def results(name):
    if name not in ("summary.json", "measurements.csv"):
        return "Unknown file", 404
    return send_from_directory(ROOT / "experiments", name)


@app.errorhandler(RequestEntityTooLarge)
def oversized(_):
    return jsonify(error="Choose a file up to 16 MB."), 413


@app.post("/api/analyze")
def analyze():
    try:
        settings = Settings.parse(json.loads(request.form.get("settings", "{}")))
        file = request.files.get("file")
        entry = None
        if file is not None:
            try:
                image, count = decode(file.read(), int(request.form.get("page", "1")))
            except (
                ValueError,
                OverflowError,
                RuntimeError,
                OSError,
                Image.DecompressionBombError,
                cv.error,
            ) as exc:
                raise ValueError(
                    "Cannot read that page. Use a valid JPG, PNG, WebP or unlocked PDF within the size limits."
                ) from exc
        else:
            entry = SAMPLES.get(request.form.get("sample"))
            if not entry:
                raise ValueError("Choose a sample or upload a file.")
            image, count = sample(entry), 1
        stages, stats, regions = process(image, settings)
        metrics = evaluate(entry, stages, stats, regions) if entry else None
        return jsonify(
            stats=stats,
            regions=regions,
            metrics=metrics,
            pages=count,
            stages={name: encode(img) for name, img in stages.items()},
        )
    except (ValueError, cv.error) as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5044, debug=False)
