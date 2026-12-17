# Dataset card

InkLab composites are an adaptation of [ClozeFormHandwriting v1.0](https://doi.org/10.5281/zenodo.18851954), Shrey Chandola, Manikandan Ravikiran and Rohit Saluja (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapted sheets, reference data and handwriting reproduced in the examples and report retain this attribution and license. The original authors have no affiliation with this project.

**Associated paper** — Chandola, S., Ravikiran, M. and Saluja, R. (2025). *How far are we from Automatic Grading of Handwritten Cloze Form Questions?* International Conference on Artificial Intelligence in Education, 336–343, Springer.

## Scope and construction

The source release contains 3,000 cropped handwritten classroom responses. InkLab uses 192 different word image files from the original train and test folders. The [source list](sources.json) fixes their paths, order and SHA-256 hashes. No writer identities or original full exams are included. No recognizer is trained. This experiment uses its own page split for line detection and makes no claim about generalization to new writers.

- Each of eight 720 × 920 reference sheets has eight rows of three resized words. Source images are converted to grayscale, scaled and placed on a uniform background. Row contents are unrelated words. No names, grades or student records are added.
- Each sheet is rotated by a known signed angle of magnitude 1.5–6.5 degrees, then degraded in four separate ways. One variant has a diagonal shadow, one has a 7-pixel motion blur, one has Gaussian and impulse noise, and one retains only 27% of the stroke contrast. All include random noise and JPEG compression. The generator uses seed 444.
- S01–S02 are development layouts (8 captures). S03–S08 are test layouts (24 captures). The four variants of each layout always stay together. No source image is reused across layouts. Different versions of a single layout are correlated.
- [Manifest](manifest.json) entries contain the applied angle, condition, split, unrotated boxes in x, y, width, height order, and the starting index of 24 consecutive source records. Each reference sheet is aligned to its capture by applying that angle before computing photometric quality. The clean ink proxy is intensity below 150 on that aligned reference.
- Line boxes for S03 and S04 were set by visual inspection of the reference pages by the coding assistant, stored in [visual_boxes.json](visual_boxes.json). Other boxes are computed from the known row positions and ink extent. These are synthetic layout labels with no independent human validation.

## Rebuild

The bundled pages work offline. To regenerate them from the source files, download and extract the [v1.0 release](https://github.com/Shrey0900/ClozeFormHandwriting/tree/v1.0). From the InkLab repository root run the following command with the directory containing the upstream data folder.

```sh
python -m scripts.build_dataset /path/to/ClozeFormHandwriting-1.0
```

The script checks each SHA-256 digest and overwrites the derived pages, references and manifest. JPEG encoding can vary between OpenCV builds. Rerun the benchmark after regenerating the images.

## Appropriate interpretation

The current benchmark tests isolated, regularly spaced lines. It contains no printed questions, ruled paper, diagrams, occlusion or perspective warps. It cannot justify an accuracy claim about real full examination sheets. Use only permitted, anonymized pages for further validation.
