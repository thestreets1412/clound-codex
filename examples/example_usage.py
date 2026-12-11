import json
from ng_extractor import ExtractorConfig, NGResultExtractor
from examples.synthetic_grid import make_grid


if __name__ == "__main__":
    image = make_grid([False, True, True, True])
    config = ExtractorConfig((0,0,640,160),(0,240),(480,640),expected_rows=4)
    result = NGResultExtractor(config).extract(image, expect_ng=True)
    print(json.dumps(result.to_dict(), indent=2))
