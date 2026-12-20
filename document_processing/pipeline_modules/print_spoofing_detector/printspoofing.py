from ..base_module import BaseModule
from typing import Union
from pathlib import Path
import numpy as np


class PrintSpoofing(BaseModule):
    """Detects printout spoofing in document images.

    .. deprecated:: 4.17.0
        Legacy ``models-v4`` 224x224 single-frame classifier has high false-positive
        rate on flatbed scans (20 %) and unseen blank types (e.g. birth certificates)
        because downscaling to 224x224 destroys halftone/re-capture micro-textures.
        Retained for backward compatibility and conformance; do not surface its raw
        verdict directly as a user-facing forgery accusation.

    Analyzes image to identify fakes and photocopies.
    Provides prediction and confidence score.

    Attributes:
        threshold (float): Minimum confidence threshold
            for classifying as original (default: 0.9)

    """
    def __init__(self, model_format: str = 'ONNX', device='cpu', verbose=False, runtime: str = None,
                 intra_op_num_threads: int = None):
        """Initializes the anti-spoofing model."""
        self.model_name = 'PrintSpoofing'
        self.threshold = 0.9
        super().__init__(self.model_name, model_format=model_format, device=device, verbose=verbose, runtime=runtime,
                         intra_op_num_threads=intra_op_num_threads)

    def predict(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Classifies if image is a spoofed printout.

        Args:
            img (ndarray): Document image

        Returns:
            tuple:
                bool/str: Spoof prediction
                float: Confidence score
        """
        img = self.load_img(img)
        result, conf = self.model.predict(img)[0]
        if conf < self.threshold:
            meta = {
                self.model_name: ('FAKE', conf)
            }
        else:
            meta = {
                self.model_name: (result, conf)
            }
        return meta







