from pathlib import Path
from typing import List, Union

import numpy as np

from ..base_module import BaseModule
from ..ocr_batch import predict_batch_padded
from ..ocr_corrections import check_ddmmyyyy, check_rus_sex, strip_day_quote, strip_edge_dots

_CFG_KEY = {'accurate': 'OCRCyrillicAccurate', 'fast': 'OCRCyrillicFast'}

_RU_NAME_FIELDS = ('Last_name_ru', 'First_name_ru', 'Birth_place_ru',
                   'Living_region_ru', 'Middle_name_ru', 'Issue_organization_ru')

#: Date fields, whatever engine reads them. NEITHER engine reads the printed
#: separator of a digit date: '22.06.2010' comes back as '22/06/2010' from both.
#: The Latin engine has always repaired that in fix_errors, so the damage only
#: became visible when birth-certificate dates moved to the Cyrillic route (they
#: had to: the 2018 blank spells its months out). Same repair, same list of
#: fields - BY NAME, not by content, so the normalization can never reach a
#: series or a document number that happens to hold eight digits.
_DATE_FIELDS = ('Issue_date', 'Birth_date', 'Expiration_date',
                'Father_birth_date', 'Mother_birth_date', 'Act_date')


class OCRCyrillic(BaseModule):
    """v2 Cyrillic OCR engine (MobileNetV4 'accurate' / EdgeNext 'fast').

    Recognizes Cyrillic text (Russian names, places, organizations) plus digits
    and punctuation. Decoding (greedy CTC + per-step alphabet masking) happens
    inside the model wrapper via ``OCRProbsPostprocessing``; ``predict`` returns
    the decoded string, ``predict_fv`` the raw softmax matrix ``[1, T, C]`` for
    the regex-constrained (beam-search) path.
    """

    def __init__(self, tier: str = 'accurate', model_format: str = 'ONNX', device='cpu', verbose: bool = False):
        assert tier in _CFG_KEY, f"tier must be one of {list(_CFG_KEY)}"
        self.tier = tier
        self.model_name = 'OCRCyrillic'
        super().__init__(self.model_name, model_format=model_format, device=device,
                         verbose=verbose, cfg_key=_CFG_KEY[tier])

    @property
    def supports_space(self) -> bool:
        """True when the loaded Cyrillic OCR model has ``' '`` in its alphabet
        (line-level ``accurate`` v3.1+); ``fast`` remains word-level without space."""
        post = self.model.postprocessings[0] if self.model.postprocessings else None
        return ' ' in getattr(post, 'alphabet', '')

    def predict(self, img: Union[str, Path, np.ndarray], allow_space: bool = False) -> dict:
        """Recognize text -> {'OCRCyrillic': {'ocr_output': <str>}}.

        Defaults to ``allow_space=False`` for backwards-compatible single-word
        reading; pass ``allow_space=True`` when reading a whole multi-word line.
        """
        if not allow_space and self.supports_space:
            probs = self.model.predict_fv(img)[0]
            ocr_output = self.model.postprocessings[0](probs, allow_space=False)
        else:
            ocr_output = self.model.predict(img)[0]
        return {self.model_name: {'ocr_output': ocr_output}}

    def predict_fv(self, img: Union[str, Path, np.ndarray]) -> dict:
        """Raw softmax CTC matrix (no decode), wrapped for the regex path."""
        ocr_raw_output = self.model.predict_fv(img)
        return {self.model_name: {'ocr_raw_output': ocr_raw_output}}

    def predict_batch(
        self,
        patches: List[np.ndarray],
        allow_spaces: List[bool] | None = None,
    ) -> List[str]:
        """Decode many word/line patches in one padded-batch inference call.

        GPU-only optimization (see ocr_batch.py): avoids one CUDA graph
        recompile per distinct patch width. On CPU, use `predict` per patch
        instead (batching does not help there). Defaults to ``allow_space=False``
        per patch to match ``predict()``.
        """
        if allow_spaces is None and self.supports_space:
            allow_spaces = [False] * len(patches)
        return predict_batch_padded(self.model, patches, allow_spaces=allow_spaces)

    def fix_errors(self, field_type: str, text: str) -> str:
        """Apply field-specific corrections (dates, sex, stray dots on names)."""
        if field_type in _DATE_FIELDS:
            # Rewrites only when the text holds exactly eight digits, so a date
            # spelled out in words passes through untouched - «15 ОКТЯБРЯ 2020 Г.»
            # has six, and SNILS reaches this per word ('26', 'СЕНТЯБРЯ', '1997')
            # with four at most. A day read with the closing quote as a comma or
            # a dot ('28,') loses the mark (strip_day_quote).
            try:
                return strip_day_quote(check_ddmmyyyy(text))
            except ValueError:
                return strip_day_quote(text)
        if field_type == 'Sex_ru':
            return check_rus_sex(text)
        if field_type in _RU_NAME_FIELDS:
            return strip_edge_dots(text)
        return text
