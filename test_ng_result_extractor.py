import unittest

import cv2
import numpy as np

from ng_result_extractor import GridConfig, NGResultExtractor, OCRValue


class ExtractorTests(unittest.TestCase):
    def run_case(self, flags, adaptive=False, confidence=99, bgra=False):
        image = np.full((len(flags)*30, 400, 3), 255, np.uint8)
        for i, flag in enumerate(flags):
            if flag:
                image[i*30:(i+1)*30, 300:] = (0, 0, 255)
            if adaptive:
                cv2.line(image, (0, i*30), (299, i*30), (80, 80, 80), 1)
        calls = []
        def reader(cell, numeric):
            calls.append(numeric)
            return OCRValue("12.3" if numeric else "P01", confidence)
        config = GridConfig((0, 0, 400, image.shape[0]), (0, 100),
                            (300, 400), row_height=None if adaptive else 30)
        if bgra:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        rows = NGResultExtractor(config, reader).extract(image)
        self.assertEqual([r.row_index for r in rows],
                         [i for i, flag in enumerate(flags) if flag])
        self.assertEqual(calls, [False, True]*sum(flags))
        return rows

    def test_adjacent(self):
        self.run_case([False, True, True, True, False, True])

    def test_all_ng(self):
        self.run_case([True]*6, bgra=True)

    def test_no_ng(self):
        self.run_case([False]*6)

    def test_adaptive(self):
        self.run_case([True, True, False, True, True], adaptive=True)

    def test_low_confidence(self):
        self.assertEqual(self.run_case([True], confidence=20)[0].verification,
                         "UNVERIFIED")

    def test_invalid_roi(self):
        config = GridConfig((0, 0, 400, 300), (0, 100), (300, 400), row_height=30)
        with self.assertRaises(ValueError):
            NGResultExtractor(config).extract(np.zeros((30,400,3), np.uint8))

    def test_partial_row(self):
        config = GridConfig((0, 0, 400, 31), (0, 100), (300, 400), row_height=30)
        with self.assertRaises(ValueError):
            NGResultExtractor(config).extract(np.zeros((31,400,3), np.uint8))


if __name__ == "__main__":
    unittest.main()
