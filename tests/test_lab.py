import csv
import io
import json
import unittest

import cv2 as cv
import numpy as np
from PIL import Image

from app import app
from inklab.data import DATA, ROOT, records, sample
from inklab.metrics import evaluate, match_lines, quality
from inklab.pipeline import Settings, estimate_angle, local_ink, process, rotate


class PipelineTests(unittest.TestCase):
    def test_integral_matches_box_mean(self):
        page = np.random.default_rng(9).integers(0, 256, (100, 80), dtype=np.uint8)
        mean = cv.blur(page.astype(float), (11, 11), borderType=cv.BORDER_REFLECT_101)
        np.testing.assert_array_equal(local_ink(page, 11, 9), 255 * (page < mean - 9))

    def test_angle_sign_and_scale(self):
        im = np.zeros((500, 400), np.uint8)
        im[60:440:42, 38:350] = 255
        for degrees in (-4, 3):
            a = estimate_angle(rotate(im, degrees, True), "projection")
            self.assertLess(abs(degrees + a), 0.6)

    def test_blank_page(self):
        images, stats, regions = process(np.full((120, 150, 3), 255, np.uint8))
        self.assertEqual(regions, [])
        self.assertEqual(stats["rotation"], 0)
        self.assertEqual(cv.countNonZero(images["mask"]), 0)

    def test_duplicate_predictions_do_not_double_count(self):
        r = dict(x=10, y=20, width=30, height=10)
        m = match_lines([[10, 20, 40, 30]], [r, r])
        self.assertEqual(m["precision"], 0.5)
        self.assertEqual(m["recall"], 1)

    def test_psnr_and_ssim(self):
        a = np.zeros((200, 120), np.uint8)
        self.assertAlmostEqual(quality(a, a)["ssim"], 1)
        self.assertIsNone(quality(a, a)["psnr"])
        self.assertAlmostEqual(quality(a, a + 255)["psnr"], 0)

    def test_settings_validation(self):
        for bad in (
            {"kernel": 2},
            {"foo": 1},
            {"window": 50},
            {"clip": float("nan")},
            {"offset": True},
        ):
            with self.assertRaises(ValueError):
                Settings.parse(bad)

    def test_different_width_changes_groups(self):
        page = sample(records()[0])
        self.assertLess(
            process(page)[1]["lines"], process(page, Settings(join=19))[1]["lines"]
        )

    def test_dataset_integrity(self):
        rows = records()
        self.assertEqual(len(rows), 32)
        dev, test = [
            {e["layout"] for e in rows if e["split"] == s} for s in ("dev", "test")
        ]
        self.assertFalse(dev & test)
        sources = json.loads((DATA / "sources.json").read_text())
        self.assertEqual(len({s["sha256"] for s in sources}), 192)
        for e in rows:
            self.assertEqual(sample(e).shape, (920, 720))
            self.assertEqual(len(e["boxes"]), 8)
            self.assertTrue((DATA / "reference" / (e["layout"] + ".png")).exists())

    def test_benchmark_consistency(self):
        with (ROOT / "experiments/measurements.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 360)
        self.assertEqual(len({(r["config"], r["sample"]) for r in rows}), 360)
        e = next(e for e in records() if e["id"] == "S03-shadow")
        m = evaluate(e, *process(sample(e)))
        self.assertGreater(m["ink_f1"], 0.75)
        self.assertGreater(m["f1"], 0.85)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_sample(self):
        data = self.client.post("/api/analyze", data={"sample": "S04-faint"}).get_json()
        self.assertEqual(len(data["stages"]), 10)
        self.assertIn("f1", data["metrics"])

    def test_invalid_file(self):
        for blob in (b"broken", b"%PDF-bad"):
            r = self.client.post(
                "/api/analyze", data={"file": (io.BytesIO(blob), "bad.pdf")}
            )
            self.assertEqual(r.status_code, 400)

    def test_upload_has_no_reference(self):
        r = self.client.post(
            "/api/analyze",
            data={
                "file": (
                    io.BytesIO((DATA / "pages/S01-noise.jpg").read_bytes()),
                    "input.jpg",
                )
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.get_json()["metrics"])

    def test_pdf_pages(self):
        stream = io.BytesIO()
        a, b = (
            Image.new("RGB", (120, 170), "white"),
            Image.new("RGB", (120, 170), "gray"),
        )
        a.save(stream, format="PDF", save_all=True, append_images=[b])
        for page, code in [(2, 200), (3, 400)]:
            r = self.client.post(
                "/api/analyze",
                data={
                    "page": str(page),
                    "file": (io.BytesIO(stream.getvalue()), "scan.pdf"),
                },
            )
            self.assertEqual(r.status_code, code)
            if code == 200:
                self.assertEqual(r.get_json()["pages"], 2)
                self.assertAlmostEqual(
                    r.get_json()["stats"]["brightness"], 128, delta=2
                )

    def test_unknown_sample(self):
        self.assertEqual(
            self.client.post("/api/analyze", data={"sample": "../file"}).status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
