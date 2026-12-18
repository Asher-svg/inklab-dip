# InkLab

**Handwritten answer-sheet enhancement and line segmentation**<br>
CEN 444 · Digital Image Processing Lab · Fall 2026 · Bahria University Islamabad, H-11<br>
Muhammad Asher and Abdul Wahab Babar

InkLab straightens and enhances scanned handwriting, extracts ink, then measures candidate lines. The local Python and OpenCV application includes a browser interface, 32 sample images, reference labels and reproducible comparisons. Optional English handwriting recognition uses a bundled model. The app requires no account or API key.

[Open the live demo](https://inklab-dip.vercel.app/) · [Technical report](reports/InkLab-Report.pdf) · [Dataset and attribution](data/README.md) · [Example outputs](reports/example/) · [360 measurements](experiments/measurements.csv) · [Demo guide](DEMO.md)

![InkLab workspace comparing a shadowed sheet to eight extracted lines](reports/workspace.png)

## Hosted demo

The [Vercel deployment](https://inklab-dip.vercel.app/) runs the same OpenCV analysis as the local app. Try the bundled samples without installing anything. Uploaded files are sent to Vercel for processing each time you analyze a page, change settings, request a transcript or export a stage. Use only anonymized, permitted files up to 4 MB. Use the local version for private pages or larger files up to 16 MB.

Hosted previews are compressed after analysis. PNG export uses the full processed resolution. The displayed benchmark table comes from the recorded experiments, while the workspace shows runtime for the current request.

## Read a handwritten page

1. Use **Open file** and select a sharp, upright image or PDF of one column of dark handwriting on light paper. Choose a page for a PDF.
2. **Auto** estimates filter strength, contrast, threshold settings and minimum area. It looks for repeated horizontal ruling and dark margins, then splits the cleaned ink at gaps between rows. Check for one box per row. Changing a control switches to **Tune rows**. Select **Auto** to recalculate.
3. Select **Read handwriting** below the images. Open **Compare with handwriting** to see a crop of the selected line, the raw OCR and the editable English draft. Use the arrows to move through the lines. An **Edge** warning means that a row may extend outside the photo. Check the source before trying to complete it. Edit the draft and select **Copy text**, **Save TXT** or **Print / PDF**. Choose **Save as PDF** in the browser print dialog to save selectable text.
4. Drafts stay in the current browser tab while switching PDF pages. Save your work before opening another file, switching samples or reloading the page. A new reading may replace the draft.

On a ruled page, ink and paper can touch the same printed line. Auto tests a second threshold on the lighting-corrected page. When the dark layer separates the writing from the printed guides, it uses that layer for the row boxes. A small difference between ink and rule angles can be corrected by vertical shear, which keeps the side edges in view.

The reader uses the bundled [English PP-OCRv5 model](models/README.md) through ONNX Runtime on the same server as OpenCV. There is no separate OCR service. Up to 100 boxes can be read per request. The model can misread cursive, punctuation, names and numbers even on correctly segmented pages. The decoder compares possible character sequences using English frequencies from pyspellchecker. It also checks longer words against the current page and the English dictionary. Spelling suggestions can change a word incorrectly. The **Raw OCR** field shows the model output before English correction. Review flags indicate low model scores, altered readings or boxes near the side edges. They can miss errors. Crop the page if a border, another column or a strong perspective angle affects the result.

The report and benchmark describe the **Classic** method, which remains the default on bundled samples. Auto and transcription are additional features. The reported F1 values do not measure their accuracy.

## Run locally

On macOS with Python 3.13, double-click **Start InkLab.command** in the project folder or follow the terminal instructions below. Keep the terminal open during the demo.

Use Python 3.11–3.13. Python 3.13 was tested on Apple Silicon. Install dependencies while online, then run the demo offline.

```sh
git clone https://github.com/Asher-svg/inklab-dip.git
cd inklab-dip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

On Windows, after cloning, use these commands from the repository directory.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py
```

Open [127.0.0.1:5044](http://127.0.0.1:5044). The interface runs on your computer. Choose a sample, drop an image or select a PDF page. Limits are 16 MB per file and 24 megapixels per photograph. Images are processed at up to 1,600 pixels on the long side. Uploads are processed in memory. Keep the local development server on loopback. Press Ctrl+C to stop it.

## What to try

1. Select **Sheet 03 · Uneven lighting**. Click each stage from Gray through Regions. Click a sheet to enlarge it.
2. Reduce **Closing width** from 45 to 19. The same ink separates into 22 candidate boxes instead of eight. Inspect the updated line F1 and open Region measurements.
3. Reset, then try Motion blur. Compare the line F1 with the ink F1 to distinguish line detection from stroke preservation.
4. Export a PNG, box measurements as CSV, or parameters and scores as JSON. Choose a benchmark row to load its settings.

## Classic pipeline

1. Decode and convert to grayscale. Compare median, Gaussian and bilateral filters.
2. Estimate the paper using morphological closing and blur, divide out uneven lighting and apply CLAHE.
3. Threshold using an integral-image local mean, Otsu or a global cutoff. Estimate skew from row projections or a Hough transform and rotate the mask and page together.
4. Optionally open the mask, remove small connected components, dilate, close horizontal gaps and extract contours.
5. Measure bounding boxes, ink area, density and component count. Boxes can include both printed and handwritten content. The optional reader runs after detection. The app does not assign marks.

## Measured results

Page means on 24 held-out composites from six layouts. Line F1 uses one-to-one matching at IoU ≥ 0.50. Ink F1 measures pixels. PSNR and SSIM compare the corrected grayscale image with its aligned reference before local contrast enhancement and deskew.

| Configuration | Line F1 | Ink F1 | PSNR (dB) | SSIM |
|---|---:|---:|---:|---:|
| Raw + global | 0.361 | 0.441 | 17.40 | 0.584 |
| Default | 1.000 | 0.809 | 24.00 | 0.863 |
| Otsu threshold | 0.998 | 0.827 | 24.00 | 0.863 |
| Closing width 19 | 0.347 | 0.809 | 24.00 | 0.863 |

The wide spacing makes line detection easier. Blurred pages reached only 0.615 mean ink F1. These controlled results do not estimate accuracy on real full exams. Uploaded pages have no matched reference, so the app shows descriptive measurements only.

## Test or reproduce

From the activated environment, run the following commands. The second regenerates both result files. Restart the app or refresh the page to reload the summary. Runtime depends on hardware.

```sh
python -m unittest discover -s tests -v
python -m scripts.benchmark
```

| File | Responsibility |
|---|---|
| [app.py](app.py) | Local Flask service, file validation and PDF rendering |
| [inklab/pipeline.py](inklab/pipeline.py) | Settings, filters, skew, segmentation, features |
| [inklab/adaptive.py](inklab/adaptive.py) | Image-based parameter selection, ruling and margin detection, row grouping |
| [inklab/transcribe.py](inklab/transcribe.py) | Optional English line recognition and review flags |
| [inklab/english.py](inklab/english.py) | English decoding and spelling suggestions |
| [inklab/metrics.py](inklab/metrics.py) | Quality, overlap and stroke scores |
| [inklab/data.py](inklab/data.py) | Reference alignment and annotations |
| [scripts/benchmark.py](scripts/benchmark.py) | Fifteen experimental configurations |
| [templates](templates/) and [static](static/) | Interface, charts, controls and downloads |

**Data credit.** The handwriting is adapted from [ClozeFormHandwriting v1.0](https://doi.org/10.5281/zenodo.18851954) by Shrey Chandola, Manikandan Ravikiran and Rohit Saluja under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Words were resized, rearranged and degraded to simulate page captures. See the [dataset card](data/README.md) for the paper, transformations and limitations.
