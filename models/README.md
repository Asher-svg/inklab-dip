# English line recognition

This directory contains an unchanged ONNX conversion of [PaddleOCR en_PP-OCRv5_mobile_rec](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec), distributed by [RapidOCR](https://github.com/RapidAI/RapidOCR). Copyright Baidu and the PaddleOCR rights holders. Licensed under [Apache 2.0](LICENSE). See the [model provenance notice](RapidOCR-attribution.md).

[Download artifact](https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx) · SHA-256 `c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8`

InkLab uses the embedded alphabet and runs inference with ONNX Runtime. This optional post-processing step is separate from the image processing benchmark. No external OCR service is used.
