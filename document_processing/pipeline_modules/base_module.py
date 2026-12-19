from typing import Union
from pathlib import Path
import numpy as np
from ..config import DEFAULT_CFG, resolve_model_dir
from ..processing.models import ModelLoader
import cv2
import json

class BaseModule:
    """Base model class for loading and inference.

    Handles common model loading, input/output pipelines for
    machine learning models.  Child classes implement specific
    models functionality.

    Provides base predict() and predict_transform() methods for
    running inference on inputs with/without postprocessing.

    Attributes:
        model: Loaded machine learning model
        model_info: Metadata of loaded model
        model_name: Name of machine learning model

    """
    def __init__(self, model_name: str, model_format: str = 'ONNX', device='cpu', verbose: bool = False,
                 cfg_key: str = None, runtime: str = None, model_config: Path = None,
                 intra_op_num_threads: int = None):
        """Initializes base model and loads model artifact.

        Args:
            model_name: Name used as the result/meta key (and, by default, the
                models_path.yaml lookup key).
            model_format: WHICH artifact to load - the subfolder under the
                model's directory ('ONNX', or a variant such as
                'ONNX_legacy_backup' when comparing checkpoints).
            cfg_key: Optional models_path.yaml key to load the artifact from, when
                it differs from model_name (e.g. a tier-specific OCR model that
                should still report under a stable model_name).
            runtime: HOW to run it - 'ONNX' (onnxruntime) or 'OpenVINO'. These
                are separate questions: OpenVINO reads the same .onnx artifact,
                so there is no second copy of the weights and no per-runtime
                config to drift out of sync. Defaults to the artifact's own
                format.
            model_config: Optional explicit path to an alternate model.json.
            intra_op_num_threads: Optional ONNX Runtime intra-op thread cap.
        """
        lookup = cfg_key or model_name
        if model_config is not None:
            self.__model_path = Path(model_config)
        elif lookup in DEFAULT_CFG:
            self.__model_path = resolve_model_dir(lookup).joinpath(model_format, 'model.json')
        else:
            raise Exception("No path for this type of model detected in models_path.yaml")

        self.__model_info = json.loads(self.__model_path.read_bytes())
        print(f'[*] Loading model {model_name}!')
        self.model = ModelLoader(verbose=verbose)(
            self.__model_path, device=device, runtime=runtime,
            intra_op_num_threads=intra_op_num_threads,
        )
        # print('[*] Model generated!\n')


    @property
    def model_info(self) -> dict:
        """Returns info about model in dict format

        Returns:
            model info in a dict format
        """
        return self.__model_info



    def predict(self, img: Union[str, Path, np.ndarray]) -> dict:
        """
        Just passes img to net and returns result from net without any transformations

        Args:
            img: Can be Path type, str type or np.ndarray

        Returns:
            meta in dict format
        """
        pass


    def predict_transform(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Sends img to net and applies transformation function according to net result
        Args:
            img: Can be Path type, str type or np.ndarray

        Returns:
            modified img, meta in dict format
        """
        pass

    @staticmethod
    def load_img(img_path: Union[str, Path, np.ndarray]):
        """Method that loads image and converts it to RGB color mode"""
        if isinstance(img_path, (Path, str)):
            path = Path(img_path)
            img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not decode image: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(img_path, np.ndarray):
            img = img_path
        else:
            raise TypeError(f"Unsupported image type: {type(img_path).__name__}")
        return img
