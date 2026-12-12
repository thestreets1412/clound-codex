import cv2
import numpy as np
from .config import ExtractorConfig
from .models import ExtractionResult, NGRow, OCRValue
from .segmenter import TableSegmenter, SegmentationError
from .color_detector import NGColorDetector
from .preprocessor import ImagePreprocessor
from .ocr_engine import OCREngine, TesseractOCREngine
from .validator import ResultValidator


class NGResultExtractor:
    def __init__(self, config: ExtractorConfig, *, segmenter=None, color_detector=None,
                 preprocessor=None, ocr_engine: OCREngine | None = None, validator=None):
        self.config = config
        self.segmenter = segmenter if segmenter is not None else TableSegmenter()
        self.color_detector = color_detector if color_detector is not None else NGColorDetector()
        self.preprocessor = preprocessor if preprocessor is not None else ImagePreprocessor()
        self.ocr_engine = ocr_engine if ocr_engine is not None else TesseractOCREngine()
        self.validator = validator if validator is not None else ResultValidator()

    def _read(self, cell: np.ndarray, numeric: bool) -> OCRValue:
        try:
            return self.ocr_engine.recognize(self.preprocessor.process(cell), numeric=numeric)
        except Exception as exc:
            return OCRValue(error=f"{type(exc).__name__}: {exc}")

    def extract(self, image: np.ndarray, *, expect_ng: bool = False) -> ExtractionResult:
        c = self.config
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3,4):
            raise ValueError("Expected uint8 BGR/BGRA screenshot")
        x,y,w,h = c.table_roi
        if x+w > image.shape[1] or y+h > image.shape[0]:
            raise ValueError("ROI outside screenshot")
        table = image[y:y+h, x:x+w]
        if table.shape[2] == 4:
            table = cv2.cvtColor(table, cv2.COLOR_BGRA2BGR)
        edges = self.segmenter.segment(table, c)
        if len(edges) < 2 or edges[0] != 0 or edges[-1] != h or any(b-a <= 2*c.cell_inset for a,b in zip(edges,edges[1:])):
            raise SegmentationError("Invalid row boundaries returned by segmenter")
        p,q = c.parameter_column
        d = c.cell_inset
        # One mask for the complete measurement region, including possible
        # blank future columns. Never use a whole-column red ratio.
        columns = c.measurement_columns
        origin = columns[0][0]
        mask = self.color_detector.mask(table[:,origin:columns[-1][1]], c)
        candidates = {}
        for round_number, (r,s) in enumerate(columns, start=1):
            hits = []
            for i,(a,b) in enumerate(zip(edges,edges[1:])):
                ng, ratio = self.color_detector.detect(
                    mask[a+d:b-d, r-origin+d:s-origin-d], c)
                if ng:
                    hits.append((i,a,b,ratio))
            if hits:
                candidates[round_number] = hits

        detected = tuple(candidates)
        if not detected:
            warnings = ("NG trigger but no red row detected; inspect screenshot",) if expect_ng else ()
            return ExtractionResult((), len(edges)-1, warnings)
        if len(detected) != 1:
            # Fail closed: the upstream software should stop at the first
            # failed round. Do not silently choose a round or mislabel OCR.
            return ExtractionResult(
                (), len(edges)-1,
                ("Multiple NG rounds detected; inspect screenshot and column configuration",),
                ng_round=None, detected_rounds=detected)

        ng_round = detected[0]
        r,s = columns[ng_round-1]
        rows = []
        for i,a,b,ratio in candidates[ng_round]:
            parameter = self._read(table[a+d:b-d,p+d:q-d], False)
            result = self._read(table[a+d:b-d,r+d:s-d], True)
            rows.append(NGRow(i,(y+a,y+b),ratio,parameter,result,self.validator.validate(parameter,result,c)))
        return ExtractionResult(tuple(rows), len(edges)-1,
                                ng_round=ng_round, detected_rounds=detected)
