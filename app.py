"""InkLab web UI. The application decodes uploads in memory."""

import base64
import io
import json
import os
import threading
from contextlib import closing

import cv2 as cv
import numpy as np
import pypdfium2 as pdfium
from flask import (
    Flask,
    Request,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from PIL import Image, ImageOps
from werkzeug.exceptions import RequestEntityTooLarge

from inklab.data import ROOT, records, sample
from inklab.metrics import evaluate
from inklab.pipeline import Settings, process
from inklab.transcribe import recognize


class MemoryRequest(Request):
    def _get_file_stream(self, *args, **kwargs):
        return io.BytesIO()


app = Flask(__name__)
app.request_class = MemoryRequest
HOSTED = os.environ.get("VERCEL") == "1"
MAX_MB = 4 if HOSTED else 16
hosts = ["127.0.0.1", "localhost", "[::1]"]
if HOSTED:
    hosts.append(".vercel.app")
    hosts.extend(
        os.environ[k]
        for k in ("VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_BRANCH_URL")
        if os.environ.get(k)
    )
app.config.update(
    MAX_CONTENT_LENGTH=MAX_MB * 1024 * 1024 + 128 * 1024,
    TRUSTED_HOSTS=hosts,
)
SAMPLES = {e["id"]: e for e in records()}
pdf_lock = threading.Lock()


def decode(raw, page):
    if not raw or len(raw) > MAX_MB * 1024 * 1024:
        raise ValueError(f"Choose a nonempty file up to {MAX_MB} MB.")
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


def encode(img, key, edge=None):
    # Keep masks lossless. Hosted previews are compressed only after measurement.
    mask = key in ("binary", "mask", "grouped")
    if edge and max(img.shape[:2]) > edge:
        scale = edge / max(img.shape[:2])
        img = cv.resize(
            img,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_NEAREST if mask else cv.INTER_AREA,
        )
    fmt = "jpeg" if edge and not mask else "png"
    options = [cv.IMWRITE_JPEG_QUALITY, 86] if fmt == "jpeg" else []
    ok, buf = cv.imencode("." + fmt, img, options)
    if not ok:
        raise ValueError("Could not encode the image.")
    return f"data:image/{fmt};base64," + base64.b64encode(buf).decode("ascii")


@app.get("/")
def home():
    return render_template(
        "index.html", samples=list(SAMPLES.values()), hosted=HOSTED, max_mb=MAX_MB
    )


@app.get("/results/<name>")
def results(name):
    if name not in ("summary.json", "measurements.csv"):
        return "Unknown file", 404
    return send_from_directory(ROOT / "experiments", name)


@app.errorhandler(RequestEntityTooLarge)
def oversized(_):
    return jsonify(error=f"Choose a file up to {MAX_MB} MB."), 413


@app.after_request
def private_results(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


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
        mode = request.form.get("mode", "auto" if file is not None else "classic")
        stages, stats, regions = process(image, settings, mode)
        if request.form.get("action") == "transcribe":
            try:
                return jsonify(lines=recognize(stages, stats, regions))
            except ValueError:
                raise
            except Exception:
                app.logger.exception("Handwriting recognition failed")
                return jsonify(
                    error="The handwriting reader is unavailable. Please retry or check your local model installation."
                ), 503
        export = request.form.get("export")
        if export is not None:
            if export not in stages or export == "input":
                raise ValueError("Choose a processing stage to export.")
            ok, buf = cv.imencode(
                ".png", stages[export], [cv.IMWRITE_PNG_COMPRESSION, 4]
            )
            if not ok:
                raise ValueError("Could not export this stage.")
            return Response(buf.tobytes(), mimetype="image/png")
        metrics = evaluate(entry, stages, stats, regions) if entry else None
        # A smaller retry keeps high-entropy uploads under the serverless limit.
        for edge in (960, 540) if HOSTED else (None,):
            result = jsonify(
                stats=stats,
                regions=regions,
                metrics=metrics,
                pages=count,
                stages={name: encode(img, name, edge) for name, img in stages.items()},
            )
            if not HOSTED or result.content_length <= 4_300_000:
                return result
        raise ValueError("Try a smaller crop of this page.")
    except (ValueError, cv.error) as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5044, debug=False)
