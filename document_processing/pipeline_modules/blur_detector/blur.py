from ..base_module import BaseModule
from typing import Union
from pathlib import Path
import numpy as np
from .quality import QualityChecker


class Blur(BaseModule):
    """
    Blur detection
    Detects Blur, Background and faces at a canvas
    Blur has three levels 0, 5 and 10
    0 means a sharp document
    0.5 or 5 means a middle level of blur
    1 means absolutely blured document
    Background and faces are ignored, because it usually looks like blured
    In general for the whole document 1 is good and 0 is bad

    I set 0.9 of the quality level or 10% of blur for let a document passing the quality test
    """
    def __init__(self, model_format: str = 'ONNX', device='cpu', verbose: bool=False, runtime: str = None,
                 intra_op_num_threads: int = None):
        """Initializes the blur detection model."""
        self.model_name = 'Blur'
        super().__init__(self.model_name, model_format=model_format, device=device, verbose=verbose, runtime=runtime,
                         intra_op_num_threads=intra_op_num_threads)

    def predict(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Predicts overall blur score for image between 0-1.

        0 - Extremely blurred
        0.5 - Moderate blur
        1 - Sharp image

        Args:
            img: Input document image

        Returns:
            detected blur amount
        """
        canvas_size = (7, 4)
        checker = QualityChecker(self.model, canvas_size)
        image = self.load_img(img)
        quality = checker.check_image_quality(image)
        return {self.model_name: ('good' if quality > 0.9 else 'bad', quality)}

    def predict_from_tiles(self, tiles_batch: np.ndarray, coords, img: np.ndarray = None) -> dict:
        """Predict blur score from pre-packed ``(28, 128, 128, 3)`` quality tiles."""
        checker = QualityChecker(self.model, (7, 4))
        quality = checker.check_image_quality(img, precomputed_tiles=(tiles_batch, coords))
        return {self.model_name: ('good' if quality > 0.9 else 'bad', quality)}

    def predict_transform(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Predicts blur and highlights blurred regions.

        Args:
            img: Input document image

        Returns:
            Blur score, annotated version with blurred regions highlighted
        """
        canvas_size = (7, 4)
        checker = QualityChecker(self.model, canvas_size)
        image = self.load_img(img)
        quality = checker.check_image_quality(image)
        if quality > 0.9:
            meta = {
                self.model_name: ('good', quality)
            }
        else:
            transformed_image = checker.annotate_image(image, reuse=True)
            meta = {
                self.model_name: ('bad', quality),
                'warped_img': transformed_image
            }

        return meta






