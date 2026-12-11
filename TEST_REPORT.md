# Local verification

Python 3.13.5, OpenCV 4.13.0, NumPy 2.3.5, Linux sandbox: 16/16 synthetic unit tests passed. OCR mocked in these tests.

Real Tesseract smoke test: adaptive segmentation, flags [OK, NG, NG, NG]. All three NG rows detected; all three values read as 12.34. Parameter names expected PARAM1, PARAM2, PARAM3; OCR returned PARAM 1 (90), PARAM2 (90), PARAMS (47). Last row marked UNVERIFIED; first row has whitespace variation despite high confidence. Exact parameter-name assertion failed. This is a known limitation, not a passing exact OCR test. Production calibration and a known-parameter dictionary or exact-name validator are recommended if available. No actual inspection screenshots or Windows runtime tested locally.
