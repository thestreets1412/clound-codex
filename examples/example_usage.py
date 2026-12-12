import argparse
import json
import cv2
from ng_extractor import ExtractorConfig, NGResultExtractor
from examples.synthetic_grid import make_sequential_grid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, choices=(1,2,3), default=2)
    args = parser.parse_args()
    image = make_sequential_grid([False, True, True, True], ng_round=args.round)
    config = ExtractorConfig(
        table_roi=(0,0,960,160), parameter_column=(0,240),
        result_columns=((480,640),(640,800),(800,960)),
        row_height=40, expected_rows=4, hue_high_min=160)
    result = NGResultExtractor(config).extract(image, expect_ng=True)
    print(json.dumps(result.to_dict(), indent=2))
