"""Regression tests for the INTPASSPORTADDR output contract.

Two bugs this guards against (both found in the 2026-07 orchestrator audit):

1. ``_ocr`` used to ASSIGN ``meta_results['OCR']`` while ``_address_lines`` MERGES
   into it. ``_ocr`` runs later, so the recognized address was silently dropped as
   soon as ``OCROptionsINTPASSPORTADDR`` gained any field (it has none today,
   which is the only reason the bug was latent).

2. The handwriting placeholder used U+27E8/U+27E9, which cannot be encoded in
   cp1251/cp866 - printing the report on a Russian Windows console raised
   UnicodeEncodeError. Every OCR value must survive the legacy codepages.

Paths are relative to tests/ (see conftest.py, which chdirs there).
"""
from pathlib import Path

import pytest

from document_processing import Pipeline
from document_processing.pipeline.pipeline import PipelineResults

CANVASES = sorted(Path('images/AddressLines').glob('canvas_*.png'))


@pytest.fixture(scope='module')
def pipeline():
    return Pipeline(model_format='ONNX', device='cpu')


@pytest.mark.parametrize('ocr_path', ['_ocr_serial', '_ocr_batched'])
def test_ocr_does_not_clobber_address(ocr_path):
    """Whatever _address_lines already wrote must survive the OCR stage."""
    from types import SimpleNamespace
    from document_processing.pipeline.options import OCROptionsClass

    stub = object.__new__(Pipeline)
    stub.results = PipelineResults()
    stub.ocr_options = OCROptionsClass()
    stub.probe = None
    stub.ocr_cyr = SimpleNamespace(predict_batch=lambda xs: [])
    stub.ocr_lat = SimpleNamespace(predict_batch=lambda xs: [])
    # Through the private attribute deliberately: this line stands in for what
    # ``_address_lines`` wrote from inside the pipeline, and ``meta_results``
    # now hands out a copy - writing there would land in a discarded dict and
    # this test would fail for a reason unrelated to what it checks.
    stub.results._meta_results['OCR'] = {'Address': 'Г. МОСКВА УЛ. ЛЕНИНА Д. 1'}

    getattr(stub, ocr_path)({}, 'INTPASSPORTADDR')

    assert stub.results.meta_results['OCR'].get('Address') == 'Г. МОСКВА УЛ. ЛЕНИНА Д. 1'


def test_address_output_is_console_encodable(pipeline):
    """OCR output must print on a cp1251/cp866 console, not just UTF-8."""
    if not CANVASES:
        pytest.skip('No AddressLines canvas fixtures found')

    result = pipeline.process_img(CANVASES[0])
    assert result.ocr, 'Expected address OCR output'

    for key, value in result.ocr.items():
        if not isinstance(value, str):
            continue
        for encoding in ('cp1251', 'cp866'):
            try:
                value.encode(encoding)
            except UnicodeEncodeError as e:
                pytest.fail(f'OCR[{key!r}] is not {encoding}-encodable: {e}')


def _make_address_stub(borders_crop, lines_by_width):
    """Minimal Pipeline stub exercising _process_document's address fallback."""
    import numpy as np
    from document_processing.geometry import Chain, Offset

    stub = object.__new__(Pipeline)
    stub.results = PipelineResults()
    stub.probe = None
    stub.page_registrar = None
    stub.page_geometry = None
    stub.registration_stamps = None
    stub.document_detector = None
    stub._doc_year = None
    stub._input_frame_shape = None
    stub._spread_licence_candidates = []
    stub._date_lines = {}
    stub._field_lines = {}
    stub._address_line_obboxes = []
    stub.results._meta_results['Geometry'] = Chain((Offset(-10.0, -5.0),))

    stub._doctype_angle = lambda im: (
        stub.results._meta_results.__setitem__('DocType', 'INTPASSPORTADDR_ALL'),
        stub.results._meta_results['Quality'].__setitem__('DocConf', 0.85),
        stub.results._meta_results.__setitem__('Angle90', {
            'angle': 0, 'confidence': 1.0, 'warped_img': im, 'geometry': Chain(),
        }),
    )
    stub._doc_detector = lambda im: stub.results._meta_results.__setitem__(
        'DocDetector',
        {'warped_img': borders_crop, 'segm': [np.array([[0, 0], [10, 0], [10, 10]])],
         'geometry': Chain((Offset(-200.0, 0.0),))},
    )
    stub._deskew = lambda im: None
    stub._fields_detector = lambda im, rotate_licence=False: stub.results._meta_results.__setitem__(
        'TextFieldsDetector', {'bbox': [], 'warped_img': []},
    )
    stub._split_words = lambda tf, dt: None
    stub._registration_stamps = lambda im: stub.results._meta_results.__setitem__(
        'RegistrationStamps', [{'canvas_width': im.shape[1]}],
    )

    seen_widths = []

    def fake_address_lines(im):
        seen_widths.append(im.shape[1])
        lines = lines_by_width.get(im.shape[1], [])
        stub.results._meta_results['Address_lines'] = lines
        if lines:
            stub.results._meta_results.setdefault('OCR', {})['Address'] = 'Г. ИРКУТСК'

    stub._address_lines = fake_address_lines
    stub.seen_widths = seen_widths
    stub._emit = lambda *a, **kw: None
    return stub


def test_address_falls_back_to_pre_borders_when_borders_drops_stamped_page():
    import numpy as np

    upright = np.zeros((100, 160, 3), dtype=np.uint8)
    empty_half = np.zeros((100, 75, 3), dtype=np.uint8)  # 47% area of upright
    stub = _make_address_stub(
        empty_half,
        lines_by_width={75: [], 160: [{'kind': 'printed', 'p_handwritten': 0.05, 'text': 'Г. ИРКУТСК'}]},
    )

    res = stub._process_document(
        upright, ocr=True, get_doc_borders=True, find_text_fields=True,
        check_quality=False, quality_gate='off', authenticity='off',
    )

    assert stub.seen_widths == [75, 160]
    assert res.doctype == 'INTPASSPORTADDR_ALL'
    assert res.img_with_fixed_perspective.shape == upright.shape
    assert res._meta_results['RegistrationStamps'] == [{'canvas_width': 160}]
    # Geometry must be restored to pre_borders_geom (Offset(-10, -5)), not Borders Offset(-200, 0)
    assert np.allclose(res.to_input([(0.0, 0.0)]), [[10.0, 5.0]])


def test_address_still_rejects_blank_paper_as_none():
    import numpy as np

    upright = np.zeros((100, 160, 3), dtype=np.uint8)
    empty_half = np.zeros((100, 75, 3), dtype=np.uint8)
    stub = _make_address_stub(empty_half, lines_by_width={75: [], 160: []})

    res = stub._process_document(
        upright, ocr=True, get_doc_borders=True, find_text_fields=True,
        check_quality=False, quality_gate='off', authenticity='off',
    )

    assert stub.seen_widths == [75, 160]
    assert res.doctype == 'NONE'
    assert res.quality['DocConf'] == 0.0
