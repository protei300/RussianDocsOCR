from ..base_module import BaseModule
from typing import Union
from pathlib import Path
import numpy as np


class LCDSpoofing(BaseModule):
    """Detects LCD display spoofing in document images.

    .. deprecated:: 4.17.0
        Legacy ``models-v4`` 224x224 single-frame classifier loses subpixel/moire
        evidence below Nyquist during downscale and produces ~12 % false positives
        on clean documents with guilloche patterns. Retained for backward
        compatibility and conformance; do not surface its raw verdict directly
        as a user-facing screen-capture accusation.

    Analyzes image characteristics to identify spoofing from
    displays/screens. Provides a prediction and confidence score.
    0 - a fake or electronic version
    1 - a real one

    """

    def __init__(self, model_format: str = 'ONNX', device='cpu', verbose=False, runtime: str = None,
                 intra_op_num_threads: int = None):
        """Initializes the anti-spoofing model."""
        self.model_name = 'LCDSpoofing'
        super().__init__(self.model_name, model_format=model_format, device=device, verbose=verbose, runtime=runtime,
                         intra_op_num_threads=intra_op_num_threads)

    def predict(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Predicts whether image is LCD spoofed or not.

        Args:
           img (ndarray): Document image

        Returns:
           tuple:
               bool: Spoofing prediction
               float: Confidence (0-1)
        """
        img = self.load_img(img)
        result, conf = self.model.predict(img)[0]
        meta = {
            self.model_name: (result, conf)
        }
        return meta

    def predict_transform(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Stub method for future extensions"""
        meta = {}

        return meta






