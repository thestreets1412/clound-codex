# NG result extraction (PoC)

The existing screen monitor is unchanged. Extract from a saved PNG first;
after calibration, call NGResultExtractor.extract(frame) in an independent
worker using the same snapshot as the serial-number OCR.

Install dependencies in the development environment:
```powershell
pip install opencv-python numpy pytesseract
```
Tesseract executable must be installed separately and on PATH, or set
pytesseract.pytesseract.tesseract_cmd to its installed executable path.

Example config.json (illustrative pixel coordinates, NOT actual machine settings):
```json
{
  "table_roi": [100, 200, 400, 180],
  "parameter_x": [0, 100],
  "result_x": [300, 400],
  "row_height": 30,
  "red_threshold": 0.30
}
```

The ROI excludes headers and incomplete rows. Column bounds are relative to
the table crop. Set row_height to null for horizontal line detection on the
non-result columns. Fixed height is preferable for a stable UI. The adaptive
method assumes roughly uniform spacing and sufficiently visible separators.

```powershell
python ng_result_extractor.py screenshot.png config.json --output result.json
python -m unittest test_ng_result_extractor -v
```

Each row is segmented independently of the red mask. Red background in Result
is detected via two HSV hue bands; adjacent NG rows do not merge. Only NG
parameter and result cells are sent to OCR. Low-confidence or empty OCR is
marked UNVERIFIED. OCR_READ does not establish numeric correctness.

Before production, calibrate with real screenshots (including all-NG, no-NG,
scrolled, scaled and incomplete rendering cases). Validate decimal points,
negative signs and serial-number pairing separately. Only visible rows are
available. Red text alone may require a lower threshold and different
preprocessing. Keep screenshots and extracted values locally; never commit
production screenshots or serial numbers to this public repository.

The included synthetic tests mock OCR; they do not measure real OCR accuracy.
The existing monitor is not automatically wired to extraction in this PoC.
