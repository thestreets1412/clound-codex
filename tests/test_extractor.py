import unittest
import cv2
import numpy as np
from ng_extractor import ExtractorConfig, NGResultExtractor, OCRValue, SegmentationError
from ng_extractor.color_detector import NGColorDetector
from ng_extractor.preprocessor import ImagePreprocessor
from examples.synthetic_grid import make_grid


class FakeOCR:
    def __init__(self, confidence=99, error=False, value="-12.34"):
        self.calls = []
        self.confidence, self.error, self.value = confidence,error,value

    def recognize(self, image, *, numeric):
        self.calls.append(numeric)
        if self.error and numeric:
            raise RuntimeError("test timeout")
        return OCRValue(self.value if numeric else "P01", self.confidence)


class ExtractorTests(unittest.TestCase):
    def run_case(self, flags, *, adaptive=False, reader=None, bgra=False, expect_ng=False):
        image = make_grid(flags, lines=adaptive)
        if bgra:
            image = cv2.cvtColor(image,cv2.COLOR_BGR2BGRA)
        c = ExtractorConfig((0,0,640,len(flags)*40),(0,240),(480,640),
                            row_height=None if adaptive else 40, expected_rows=len(flags))
        reader = reader or FakeOCR()
        result = NGResultExtractor(c,ocr_engine=reader).extract(image,expect_ng=expect_ng)
        self.assertEqual([r.row_index for r in result.ng_rows],[i for i,v in enumerate(flags) if v])
        self.assertEqual(reader.calls,[False,True]*sum(flags))
        return result

    def test_adjacent(self):
        self.run_case([False,True,True,True,False,True])

    def test_all_ng(self):
        self.run_case([True]*5,bgra=True)

    def test_adaptive_all_ng(self):
        self.run_case([True]*5,adaptive=True)

    def test_alternating(self):
        self.run_case([True,False,True,False])

    def test_no_ng_trigger_warning(self):
        self.assertTrue(self.run_case([False]*3,expect_ng=True).warnings)

    def test_ocr_low_confidence(self):
        self.assertEqual(self.run_case([True],reader=FakeOCR(20)).ng_rows[0].verification,"UNVERIFIED")

    def test_ocr_exception_keeps_row(self):
        self.assertTrue(self.run_case([True],reader=FakeOCR(error=True)).ng_rows[0].result.error)

    def test_invalid_numeric(self):
        self.assertEqual(self.run_case([True],reader=FakeOCR(value="12.O")).ng_rows[0].verification,"UNVERIFIED")

    def test_valid_numeric(self):
        self.assertEqual(self.run_case([True]).ng_rows[0].verification,"OCR_READ")

    def test_missing_separators(self):
        c=ExtractorConfig((0,0,640,120),(0,240),(480,640),expected_rows=3)
        with self.assertRaises(SegmentationError):
            NGResultExtractor(c,ocr_engine=FakeOCR()).extract(make_grid([True]*3,lines=False))

    def test_partial_rows(self):
        c=ExtractorConfig((0,0,640,79),(0,240),(480,640),row_height=40)
        with self.assertRaises(SegmentationError):
            NGResultExtractor(c,ocr_engine=FakeOCR()).extract(make_grid([True]*2))

    def test_out_of_bounds(self):
        c=ExtractorConfig((0,0,640,120),(0,240),(480,640),row_height=40)
        with self.assertRaises(ValueError):
            NGResultExtractor(c).extract(make_grid([True]))

    def test_red_hue_wraparound(self):
        hsv=np.array([[[0,255,255],[179,255,255],[60,255,255]]],dtype=np.uint8)
        c=ExtractorConfig((0,0,640,40),(0,240),(480,640),row_height=40)
        mask=NGColorDetector().mask(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR),c)
        self.assertEqual(mask.tolist(),[[255,255,0]])

    def test_preprocessor_white_border(self):
        image=ImagePreprocessor().process(make_grid([True])[:,480:])
        self.assertEqual(image.ndim,2)
        self.assertTrue(np.all(image[0]==255))

    def test_nonresult_red_ignored(self):
        image=make_grid([False])
        image[:,:240]=(0,0,255)
        c=ExtractorConfig((0,0,640,40),(0,240),(480,640),row_height=40)
        self.assertFalse(NGResultExtractor(c,ocr_engine=FakeOCR()).extract(image).ng_rows)

    def test_offset_coordinates(self):
        image=np.pad(make_grid([False,True]),((10,5),(20,5),(0,0)),constant_values=255)
        c=ExtractorConfig((20,10,640,80),(0,240),(480,640),row_height=40)
        row=NGResultExtractor(c,ocr_engine=FakeOCR()).extract(image).ng_rows[0]
        self.assertEqual(row.bounds_y,(50,90))


if __name__ == "__main__":
    unittest.main()
