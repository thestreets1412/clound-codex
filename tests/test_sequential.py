import unittest
import cv2
import numpy as np
from dataclasses import replace
from ng_extractor import ExtractorConfig, NGResultExtractor, OCRValue
from ng_extractor.color_detector import NGColorDetector
from examples.synthetic_grid import make_sequential_grid


class IdentityPreprocessor:
    def process(self, cell):
        return cell


class CropCheckingOCR:
    def __init__(self):
        self.calls = []
        self.numeric_images = []

    def recognize(self, image, *, numeric):
        self.calls.append(numeric)
        if numeric:
            self.numeric_images.append(image.copy())
        return OCRValue("12.34" if numeric else "PARAM",99)


class SequentialTests(unittest.TestCase):
    def config(self, n, **kwargs):
        return ExtractorConfig((0,0,960,n*40),(0,240),
            result_columns=((480,640),(640,800),(800,960)),
            row_height=40, expected_rows=n, **kwargs)

    def run_case(self, flags, round_number, adaptive=False, visible_rounds=None):
        image = make_sequential_grid(flags, ng_round=round_number,
                    visible_rounds=visible_rounds)
        c = self.config(len(flags))
        if adaptive:
            c = replace(c,row_height=None)
        reader = CropCheckingOCR()
        output = NGResultExtractor(c,ocr_engine=reader,
                    preprocessor=IdentityPreprocessor()).extract(image,expect_ng=True)
        self.assertEqual(output.ng_round,round_number)
        self.assertEqual(output.detected_rounds,(round_number,))
        indices=[i for i,v in enumerate(flags) if v]
        self.assertEqual([r.row_index for r in output.ng_rows],indices)
        self.assertEqual(reader.calls,[False,True]*len(indices))
        self.assertFalse(output.warnings)
        x1,x2=c.measurement_columns[round_number-1]
        for i,cell in zip(indices,reader.numeric_images):
            np.testing.assert_array_equal(cell,image[i*40+1:(i+1)*40-1,x1+1:x2-1])
        self.assertEqual(output.to_dict()["ng_round"],round_number)
        return output

    def test_round_one_missing_future_columns(self):
        self.run_case([False,True,True,False],1)

    def test_round_two_missing_future_column(self):
        self.run_case([False,True,True,False],2)

    def test_round_three(self):
        self.run_case([True,False,True,False],3)

    def test_all_rows_ng(self):
        self.run_case([True]*8,3,adaptive=True)

    def test_one_ng_in_tall_table(self):
        self.run_case([False]*49+[True],2)

    def test_future_columns_visible_but_neutral(self):
        self.run_case([True,False],2,visible_rounds=3)

    def test_conflict_no_ocr(self):
        image=make_sequential_grid([True,False],ng_round=1,visible_rounds=3)
        image[40:80,800:960]=(0,0,255)
        reader=CropCheckingOCR()
        result=NGResultExtractor(self.config(2),ocr_engine=reader).extract(image)
        self.assertIsNone(result.ng_round)
        self.assertEqual(result.detected_rounds,(1,3))
        self.assertFalse(result.ng_rows)
        self.assertTrue(result.warnings)
        self.assertFalse(reader.calls)

    def test_no_ng_trigger(self):
        image=make_sequential_grid([False]*2,ng_round=None)
        reader=CropCheckingOCR()
        result=NGResultExtractor(self.config(2),ocr_engine=reader).extract(image,expect_ng=True)
        self.assertIsNone(result.ng_round)
        self.assertFalse(result.detected_rounds)
        self.assertTrue(result.warnings)
        self.assertFalse(reader.calls)

    def test_hue_sample(self):
        hsv=np.array([[[164,235,255],[0,255,255],[90,255,255]]],np.uint8)
        image=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
        self.assertEqual(NGColorDetector().mask(image,self.config(1)).tolist(),[[255,255,0]])
        self.assertEqual(NGColorDetector().mask(image,replace(self.config(1),hue_high_min=170)).tolist(),[[0,255,0]])

    def test_legacy_config(self):
        c=ExtractorConfig((0,0,640,80),(0,240),(480,640),40)
        image=make_sequential_grid([False,True],ng_round=1)[:,:640]
        result=NGResultExtractor(c,ocr_engine=CropCheckingOCR()).extract(image)
        self.assertEqual(result.ng_round,1)
        self.assertEqual(result.ng_rows[0].value,"12.34")

    def test_invalid_columns(self):
        c=self.config(2)
        for bounds in ((),((480,650),(640,800)),((640,800),(480,640)),((480,1000),)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                replace(c,result_columns=bounds)
        with self.assertRaises(ValueError):
            replace(c,result_column=(480,640))

    def test_invalid_hue(self):
        with self.assertRaises(ValueError):
            replace(self.config(1),hue_high_min=180)
