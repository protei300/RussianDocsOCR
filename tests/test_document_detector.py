"""Documents first (decision #142): grouping the detector's boxes and pairing two sides.

The detector has two classes - 'document' (whatever lies in the frame as one piece)
and 'page' (a page of an internal passport). A page belongs to the document it lies
in; documents come out largest first because process_img reads the first one.
process_frame reads every document and pairs the front and back of a vehicle
registration certificate by the number printed on both (issue #26).
"""
from document_processing.pipeline.pipeline import PipelineResults, pair_sides
from document_processing.pipeline_modules.document_detector import group_documents


def test_pages_belong_to_the_document_they_lie_in_and_documents_go_largest_first():
    boxes = [
        [500, 50, 700, 200, 0.9, 0, 'document'],        # a small card
        [0, 0, 400, 600, 0.95, 0, 'document'],          # a passport spread
        [10, 310, 390, 590, 0.9, 1, 'page'],            # its lower page
        [10, 10, 390, 290, 0.9, 1, 'page'],             # its upper page
        [900, 900, 950, 950, 0.5, 1, 'page'],           # a page in no document
    ]
    docs = group_documents(boxes)

    assert [d['box'] for d in docs] == [[0, 0, 400, 600], [500, 50, 700, 200]]
    assert [p['box'] for p in docs[0]['pages']] == [[10, 10, 390, 290], [10, 310, 390, 590]], 'top to bottom'
    assert docs[1]['pages'] == []


def _side(doctype, number):
    r = PipelineResults()
    r._meta_results['DocType'] = doctype
    r._meta_results['OCR'] = {'Licence_number': number} if number is not None else {}
    return r


def test_front_and_back_with_one_number_pair_up():
    docs = [_side('STS_2019', '99 87 786940'), _side('DL_2020', '99 12 345678'),
            _side('STSBACK_2019', '9987 786940')]
    pair_sides(docs)
    assert (docs[0].paired_with, docs[2].paired_with, docs[1].paired_with) == (2, 0, None)


def test_two_certificates_on_one_sheet_do_not_cross_pair():
    docs = [_side('STS_2019', '99 87 786940'), _side('STSBACK_2019', '99 80 895276'),
            _side('STS_2019', '99 80 895276'), _side('STSBACK_2019', '99 87 786940')]
    pair_sides(docs)
    assert [d.paired_with for d in docs] == [3, 2, 1, 0]


def test_an_ambiguous_or_unread_number_pairs_nothing():
    docs = [_side('STS_2019', '99 87 786940'), _side('STS_2019', '99 87 786940'),
            _side('STSBACK_2019', '99 87 786940'), _side('STSBACK_1996', None)]
    pair_sides(docs)
    assert [d.paired_with for d in docs] == [None, None, None, None]


def test_is_spread_doctype_covers_internal_and_external_passports():
    """GitHub issue #30: both internal and external passports allow two-page spreads."""
    from document_processing.pipeline.pages import is_spread_doctype

    for dt in (
        'INTPASSPORT_1997',
        'INTPASSPORT_2011',
        'INTPASSPORTADDR_ALL',
        'EXTPASSPORT_2003',
        'EXTPASSPORTBIO_2007',
    ):
        assert is_spread_doctype(dt) is True, dt

    for dt in ('DL_2020', 'DLBACK_ALL', 'STS_2019', 'SNILS_2019', 'BIRTHCERT_2018', 'NONE', '', None):
        assert is_spread_doctype(dt) is False, dt


def test_doc_detector_and_parallel_quality_pass_max_pages_2_for_extpassports():
    """Both sequential _doc_detector and parallel _quality_and_borders_parallel pass max_pages=2."""
    import numpy as np
    from document_processing.pipeline.pipeline import Pipeline

    seen = []

    class _StubDocDetector:
        model_name = 'DocDetector'

        def predict_transform(self, img, stack='auto', max_pages=2):
            seen.append(max_pages)
            return {'DocDetector': {'warped_img': img, 'segm': []}}

    class _StubQual:
        def __init__(self, name):
            self.model_name = name

        def predict(self, img):
            return {self.model_name: ('good', 0.99)}

    p = Pipeline.__new__(Pipeline)
    p.doc_detector = _StubDocDetector()
    p.glare = _StubQual('Glare')
    p.blur = _StubQual('Blur')
    p.print_spoofing = _StubQual('PrintSpoofing')
    p.lcd_spoofing = _StubQual('LCDSpoofing')

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    for dt, expected in (
        ('EXTPASSPORT_2003', 2),
        ('EXTPASSPORTBIO_2007', 2),
        ('INTPASSPORT_2011', 2),
        ('DL_2020', 1),
    ):
        seen.clear()
        p.results = PipelineResults()
        p.results._meta_results['DocType'] = dt
        p._doc_detector(img)
        p._quality_and_borders_parallel(img)
        assert seen == [expected, expected], (dt, seen)
