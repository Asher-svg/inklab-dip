"""End-to-end tests with generated input. No personal uploads are fixtures."""

import io
import itertools
import json
import unittest

import cv2 as cv
import numpy as np

from app import app
from inklab.pipeline import Settings, process, rotate


def notebook():
    page = np.full((680, 540), 245, dtype=np.uint8)
    for i, y in enumerate(range(60, 650, 47)):
        cv.line(page, (45, y), (515, y), 130, 1)
        cv.rectangle(page, (3, y - 9), (30, y + 10), 0, -1)
        if i not in (1, 7, 10):
            cv.putText(
                page,
                "HELLO WORLD" if i != 6 else "Short",
                (69, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.9,
                25,
                2,
                cv.LINE_AA,
            )
    return page


class ReaderTests(unittest.TestCase):
    def upload(self, image, **parameters):
        ok, encoded = cv.imencode(".png", image)
        self.assertTrue(ok)
        return app.test_client().post(
            "/api/analyze",
            data={
                "file": (io.BytesIO(encoded.tobytes()), "notebook.png"),
                **parameters,
            },
        )

    def test_rules_binding_and_skew(self):
        for angle in (0, 2, -4):
            with self.subTest(angle=angle):
                _, stats, regions = process(rotate(notebook(), angle), mode="auto")
                self.assertAlmostEqual(stats["rotation"], -angle, delta=0.5)
                self.assertEqual(stats["layout"]["rules"], 13)
                self.assertGreater(stats["layout"]["left_trim"], 30)
                self.assertEqual(len(regions), 10)
                self.assertTrue(all(r["x"] > 50 for r in regions))
                self.assertTrue(
                    all(
                        a["y"] + a["height"] <= b["y"]
                        for a, b in itertools.pairwise(regions)
                    )
                )

    def test_mode_defaults_and_manual_control(self):
        auto = self.upload(notebook()).get_json()["stats"]
        self.assertEqual(auto["mode"], "auto")
        settings = auto["settings"]
        Settings.parse(settings)
        settings["offset"] += 2
        response = self.upload(notebook(), mode="rows", settings=json.dumps(settings))
        self.assertEqual(response.get_json()["stats"]["settings"], settings)
        result = (
            app.test_client()
            .post("/api/analyze", data={"sample": "S03-shadow"})
            .get_json()
        )
        self.assertEqual(result["stats"]["mode"], "classic")
        self.assertEqual(self.upload(notebook(), mode="unknown").status_code, 400)

    def test_faint_scan_with_noise(self):
        page = np.full((900, 700), 240, dtype=np.uint8)
        for i in range(8):
            cv.putText(
                page,
                "Faint handwriting",
                (100, 100 + i * 95),
                cv.FONT_HERSHEY_SIMPLEX,
                1.15,
                181,
                3,
                cv.LINE_AA,
            )
        noisy = np.random.default_rng(33).normal(page, 6).clip(0, 255).astype(np.uint8)
        scaled = cv.resize(noisy, (1190, 1530))
        _, stats, regions = process(scaled, mode="auto")
        self.assertEqual(stats["settings"]["denoise"], "median")
        self.assertEqual(len(regions), 8)

    def test_reading_order_and_privacy(self):
        response = self.upload(notebook(), action="transcribe")
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = response.get_json()
        self.assertNotIn("stages", data)
        lines = data["lines"]
        self.assertEqual([r["line"] for r in lines], list(range(1, 11)))
        self.assertEqual(lines[0]["text"].replace(" ", "").upper(), "HELLOWORLD")
        self.assertIn("short", lines[5]["text"].lower())
        self.assertIsInstance(lines[0]["review"], bool)

    def test_no_writing(self):
        r = self.upload(np.full((160, 260), 255, np.uint8), action="transcribe")
        self.assertEqual(r.status_code, 400)
        self.assertIn("No writing", r.get_json()["error"])
