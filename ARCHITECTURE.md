# Architecture

Composition: `NGResultExtractor` orchestrates `TableSegmenter`, `NGColorDetector`, `ImagePreprocessor`, `OCREngine` and `ResultValidator`. Each can be injected through keyword arguments; custom implementations follow the same method signature. `ExtractorConfig` and returned dataclasses are immutable. `TesseractOCREngine` implements the structural OCR protocol. No global mutable configuration.

1. Validate/crop screenshot and normalize BGRA to BGR.
2. Segment row geometry independently of Result color (fixed height or horizontal-line morphology + projection).
3. Compute HSV mask in Result only; calculate ratio within each independent row.
4. Preprocess and OCR only flagged Parameter and Result cells, including consecutive/all-red rows.
5. Validate raw OCR, preserve failed reads and issue flags; return structured records with screenshot-relative Y bounds and warnings.

Extension example: `NGResultExtractor(config, ocr_engine=MyEngine(), segmenter=MySegmenter())`. A segmenter returns sorted boundaries including 0 and table height; OCR returns OCRValue. Numeric parsing/limit comparison can be added by replacing ResultValidator. No automatic correction of OCR strings or guesses about missing geometry.

Test strategy: fixed/adaptive, adjacent/all/alternating/no NG, hue wraparound, red outside Result, invalid geometry, BGRA, absolute Y offset, preprocessing, OCR exception/low confidence/invalid numeric. Synthetic tests cannot establish accuracy on production screenshots or Windows rendering. The caller owns synchronization, screenshot saving, retries and serial-number association.
