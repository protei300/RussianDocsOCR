from ..base_module import BaseModule
from typing import Union
from pathlib import Path
import numpy as np
from .quality import QualityChecker


class Glare(BaseModule):
    """
    Glare detection
    Detects Glare at a document.
    0 is good, it means - no glare
    1 is bad, it means - absolutely glared document

    One flash can spoil the recognition process, and I set zero level of Glare to pass the quality test
    """
    def __init__(self, model_format: str = 'ONNX', device='cpu', verbose: bool=False, runtime: str = None,
                 intra_op_num_threads: int = None):
        """Initializes glare detection model."""
        self.model_name = 'Glare'
        super().__init__(self.model_name, model_format=model_format, device=device, verbose=verbose, runtime=runtime,
                         intra_op_num_threads=intra_op_num_threads)

    def predict(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Analyzes image and returns glare score.

        Args:
            img: Input document image

        Returns:
            Glare score between 0 and 1
            (lower is better, 0 means no glare detected)
        """
        canvas_size = (7, 4)
        checker = QualityChecker(self.model, canvas_size)
        image = self.load_img(img)
        quality = checker.check_image_quality(image)
        return {self.model_name: ('bad' if quality > 0 else 'good', quality)}

    def predict_from_tiles(self, tiles_batch: np.ndarray, coords, img: np.ndarray = None) -> dict:
        """Predict glare score from pre-packed ``(28, 128, 128, 3)`` quality tiles."""
        checker = QualityChecker(self.model, (7, 4))
        quality = checker.check_image_quality(img, precomputed_tiles=(tiles_batch, coords))
        return {self.model_name: ('bad' if quality > 0 else 'good', quality)}

    def predict_transform(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Detects glare regions and highlights them.

        Args:
            img: Input document image

        Returns:
            Glare score, annotated image
        """
        canvas_size = (7, 4)
        checker = QualityChecker(self.model, canvas_size)
        image = self.load_img(img)
        quality = checker.check_image_quality(image)
        if quality > 0:
            transformed_image = checker.annotate_image(image, reuse=True)
            meta = {
                self.model_name: ('bad', quality),
                'warped_img': transformed_image
            }
        else:
            meta = {
                self.model_name: ('good', quality)
            }

        return meta






