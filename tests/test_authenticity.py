# -*- coding: utf-8 -*-
"""Unit tests for Stage 1 single-image document authenticity checks."""
from datetime import date

import pytest

from document_processing.authenticity import (
    CLEAN,
    NOT_APPLICABLE,
    OK,
    REVIEW,
    SUSPECT,
    UNAVAILABLE,
    WARN,
    evaluate_authenticity,
    normalize_authenticity_mode,
)
from document_processing.authenticity.dictionaries import translit_similarity
from document_processing.pipeline.results import PipelineResults
from document_processing.validation.fields import field_checks

TODAY = date(2026, 11, 30)

MINI_FMS = {
    '770-043': ('ОТДЕЛОМ УФМС РОССИИ ПО ГОР. МОСКВЕ ПО РАЙОНУ ЧЕРТАНОВО СЕВЕРНОЕ',),
    '340-011': ('ГУ МВД РОССИИ ПО ВОЛГОГРАДСКОЙ ОБЛАСТИ',),
    '512-002': ('ОТДЕЛОМ ВНУТРЕННИХ ДЕЛ ОКТЯБРЬСКОГО ОКРУГА ГОРОДА МУРМАНСКА',),
}


def _valid_intpassport_2011():
    return {
        'Licence_number': '18 21 759688',
        'Issue_date': '13.04.2021',
        'Birth_date': '05.05.1995',
        'Issue_organisation_code': '340-011',
        'Issue_organization_ru': 'ГУ МВД РОССИИ ПО ВОЛГОГРАДСКОЙ ОБЛАСТИ',
        'Last_name_ru': 'ИВАНОВ',
        'First_name_ru': 'ИВАН',
        'Sex_ru': 'М',
    }


def _valid_intpassport_1997():
    return {
        'Licence_number': '47 03 808660',
        'Issue_date': '05.11.2003',
        'Birth_date': '12.01.1980',
        'Issue_organisation_code': '512-002',
        'Issue_organization_ru': 'ОТДЕЛОМ ВНУТРЕННИХ ДЕЛ ОКТЯБРЬСКОГО ОКРУГА ГОРОДА МУРМАНСКА',
        'Sex_ru': 'Ж',
    }


class TestModeNormalizationAndContract:
    def test_valid_modes(self):
        assert normalize_authenticity_mode(None) == 'warn'
        assert normalize_authenticity_mode('off') == 'off'
        assert normalize_authenticity_mode(' WARN ') == 'warn'

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            normalize_authenticity_mode('reject')

    def test_unsupported_doc_type_is_unavailable(self):
        res = evaluate_authenticity({'Licence_number': '112-233-445 95'}, 'SNILS_1996', today=TODAY)
        assert res['status'] == UNAVAILABLE
        assert res['checks'] == {}

    def test_results_property_separate_from_full_report(self):
        r = PipelineResults()
        r._meta_results['DocType'] = 'INTPASSPORT_2011'
        r._meta_results['Authenticity'] = {'status': CLEAN, 'doc_type': 'INTPASSPORT_2011', 'checks': {}}
        assert r.authenticity['status'] == CLEAN
        assert 'Authenticity' not in r.full_report
        # Returns a copy, not live dict
        copy = r.authenticity
        copy['status'] = SUSPECT
        assert r.authenticity['status'] == CLEAN


class TestInternalPassportChecks:
    def test_clean_2011_passport(self):
        ocr = _valid_intpassport_2011()
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            spread_numbers={'page2': '18 21 759688', 'page3': '18 21 759688'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['status'] == CLEAN
        assert res['checks']['spread_numbers_match']['status'] == OK
        assert res['checks']['series_era_triangle']['status'] == OK
        assert res['checks']['issuer_era_consistent']['status'] == OK
        assert res['checks']['series_region_okato']['status'] == OK
        assert res['checks']['fms_code_lookup']['status'] == OK

    def test_clean_1997_passport(self):
        ocr = _valid_intpassport_1997()
        res = evaluate_authenticity(ocr, 'INTPASSPORT_1997', fms_codes=MINI_FMS, today=TODAY)
        assert res['status'] == CLEAN
        assert res['checks']['spread_numbers_match']['status'] == NOT_APPLICABLE
        assert res['checks']['series_era_triangle']['status'] == OK
        assert res['checks']['issuer_era_consistent']['status'] == OK

    def test_spread_numbers_mismatch_is_suspect(self):
        ocr = _valid_intpassport_2011()
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            spread_numbers={'page2': '18 21 759688', 'page3': '18 21 999999'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['status'] == SUSPECT
        assert res['checks']['spread_numbers_match']['status'] == SUSPECT
        assert res['checks']['spread_numbers_match']['detail']['hamming'] == 5

    def test_spread_numbers_single_digit_diff_is_warn(self):
        ocr = _valid_intpassport_2011()
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            spread_numbers={'page2': '18 21 759688', 'page3': '18 21 759683'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['checks']['spread_numbers_match']['status'] == WARN
        assert res['checks']['spread_numbers_match']['detail']['hamming'] == 1
        assert res['status'] == REVIEW

    def test_spread_numbers_downgraded_when_ocr_mismatch(self):
        ocr = _valid_intpassport_2011()
        fc = {'Licence_number': {'status': 'mismatch', 'checks': [], 'notes': []}}
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            field_checks=fc,
            spread_numbers={'page2': '18 21 759688', 'page3': '18 21 999999'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['checks']['spread_numbers_match']['status'] == WARN
        assert res['status'] == REVIEW

    def test_series_newer_than_issue_is_suspect_asymmetric(self):
        # Blank printed in 2023 but issued in 2018 (+5y -> suspect)
        ocr = _valid_intpassport_2011()
        ocr['Licence_number'] = '18 23 759688'
        ocr['Issue_date'] = '10.05.2018'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['series_era_triangle']['status'] == SUSPECT

        # Blank printed +2y ahead -> warn (seen in rare real end-of-year batches)
        ocr['Licence_number'] = '18 20 759688'
        res2 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res2['checks']['series_era_triangle']['status'] == WARN

        # Blank 5 years older than issue -> warn (old stock)
        ocr['Licence_number'] = '18 16 759688'
        ocr['Issue_date'] = '10.05.2021'
        res3 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res3['checks']['series_era_triangle']['status'] == WARN

    def test_blank_era_mismatch_1997_vs_2011(self):
        # 1997 blank (no MRZ) issued in 2018 -> suspect
        ocr = _valid_intpassport_1997()
        ocr['Licence_number'] = '47 18 808660'
        ocr['Issue_date'] = '05.11.2018'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_1997', fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['series_era_triangle']['status'] == SUSPECT

        # 2011 blank (with MRZ) issued in 2005 -> suspect
        ocr2 = _valid_intpassport_2011()
        ocr2['Licence_number'] = '18 05 759688'
        ocr2['Issue_date'] = '13.04.2005'
        res2 = evaluate_authenticity(ocr2, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res2['checks']['series_era_triangle']['status'] == SUSPECT

    def test_issuer_agency_era_mismatch(self):
        # UFMS claiming issuance in 2022 -> suspect
        ocr = _valid_intpassport_2011()
        ocr['Issue_date'] = '13.04.2022'
        ocr['Issue_organization_ru'] = 'ОТДЕЛОМ УФМС РОССИИ ПО ГОР. МОСКВЕ'
        ocr['Issue_organisation_code'] = '770-043'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['issuer_era_consistent']['status'] == SUSPECT

        # OVD claiming issuance in 2016 -> suspect
        ocr['Issue_date'] = '13.04.2016'
        ocr['Licence_number'] = '18 16 759688'
        ocr['Issue_organization_ru'] = 'ОТДЕЛОМ ВНУТРЕННИХ ДЕЛ ЛЕНИНСКОГО РАЙОНА'
        res2 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res2['checks']['issuer_era_consistent']['status'] == SUSPECT

    def test_okato_region_check(self):
        ocr = _valid_intpassport_2011()
        ocr['Licence_number'] = '00 21 759688'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['series_region_okato']['status'] == SUSPECT

        ocr['Licence_number'] = '02 21 759688'  # not an OKATO code -> warn
        res2 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res2['checks']['series_region_okato']['status'] == WARN

    def test_fms_code_lookup_soft_checks(self):
        ocr = _valid_intpassport_2011()
        # Unknown code -> warn
        ocr['Issue_organisation_code'] = '999-999'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['fms_code_lookup']['status'] == WARN

        # Known code (340-011 = Volgograd) paired with Moscow authority -> warn
        ocr['Issue_organisation_code'] = '340-011'
        ocr['Issue_organization_ru'] = 'ГУ МВД РОССИИ ПО ГОР. МОСКВЕ'
        res2 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res2['checks']['fms_code_lookup']['status'] == WARN

        # Empty registry -> not_applicable when passed None? (load_fms_codes may exist on disk)
        res3 = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes={}, today=TODAY)
        assert res3['checks']['fms_code_lookup']['status'] == WARN


class TestExternalPassportChecks:
    def test_clean_biometric_extpassport(self):
        ocr = {
            'Licence_number': '75 1234567',
            'Issue_date': '15.03.2020',
            'Expiration_date': '15.03.2030',
            'Sex_ru': 'Ж',
            'Sex_en': 'F',
            'Last_name_ru': 'ЩЕРБАКОВА',
            'Last_name_en': 'SHCHERBAKOVA',
            'First_name_ru': 'ЮЛИЯ',
            'First_name_en': 'IULIIA',
        }
        res = evaluate_authenticity(ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        assert res['status'] == CLEAN
        assert res['checks']['ext_series_type_match']['status'] == OK
        assert res['checks']['ext_sex_match']['status'] == OK
        assert res['checks']['ext_name_translit']['status'] == OK

    def test_series_vs_blank_and_validity_mismatch(self):
        ocr = {
            'Licence_number': '64 1234567',  # 5-year series on biometric blank
            'Issue_date': '15.03.2020',
            'Expiration_date': '15.03.2030',
            'Sex_ru': 'М',
            'Sex_en': 'M',
        }
        res = evaluate_authenticity(ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        assert res['checks']['ext_series_type_match']['status'] == SUSPECT
        assert res['status'] == SUSPECT

    def test_sex_mismatch_is_suspect(self):
        ocr = {
            'Licence_number': '72 1234567',
            'Issue_date': '15.03.2020',
            'Expiration_date': '15.03.2030',
            'Sex_ru': 'М',
            'Sex_en': 'F',
        }
        res = evaluate_authenticity(ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        assert res['checks']['ext_sex_match']['status'] == SUSPECT

    def test_name_translit_divergence_is_warn(self):
        ocr = {
            'Licence_number': '72 1234567',
            'Last_name_ru': 'ПЕТРОВ',
            'Last_name_en': 'SMIRNOV',
            'First_name_ru': 'ИВАН',
            'First_name_en': 'IVAN',
        }
        res = evaluate_authenticity(ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        assert res['checks']['ext_name_translit']['status'] == WARN
        assert res['status'] == REVIEW


class TestDrivingLicenceChecks:
    def test_clean_dl_2020_federal_series_99(self):
        ocr = {
            'Licence_number': '99 10 348011',
            'Issue_date': '04.07.2019',
            'Expiration_date': '04.07.2029',
            'Issue_organisation_code': '7201',
            'Driver_class': 'B B1 M',
            'Last_name_ru': 'КУЗНЕЦОВ',
            'Last_name_en': 'KUZNETSOV',
            'First_name_ru': 'АЛЕКСЕЙ',
            'First_name_en': 'ALEKSEI',
        }
        res = evaluate_authenticity(ocr, 'DL_2020', today=TODAY)
        assert res['status'] == CLEAN
        assert res['checks']['dl_number_format']['status'] == OK
        assert res['checks']['dl_categories_valid']['status'] == OK
        assert res['checks']['dl_region_match']['status'] == NOT_APPLICABLE
        assert res['checks']['dl_era_consistent']['status'] == OK
        assert res['checks']['dl_name_translit']['status'] == OK

    def test_dl_regional_series_and_invalid_category(self):
        ocr = {
            'Licence_number': '78 33 935811',
            'Issue_date': '29.10.2017',
            'Expiration_date': '29.10.2027',
            'Issue_organisation_code': '7816',
            'Driver_class': 'B B1 X9',
        }
        res = evaluate_authenticity(ocr, 'DL_2011', today=TODAY)
        assert res['checks']['dl_region_match']['status'] == OK
        assert res['checks']['dl_categories_valid']['status'] == WARN
        assert res['status'] == REVIEW

    def test_dl_2020_with_impossible_2014_issue_date_is_suspect(self):
        ocr = {
            'Licence_number': '99 10 348011',
            'Issue_date': '04.07.2014',
            'Expiration_date': '04.07.2024',
        }
        res = evaluate_authenticity(ocr, 'DL_2020', today=TODAY)
        assert res['checks']['dl_era_consistent']['status'] == SUSPECT

    def test_translit_similarity_across_standards(self):
        assert translit_similarity('ЮЛИЯ', 'IULIIA') >= 0.85
        assert translit_similarity('ЮЛИЯ', 'YULIYA') >= 0.85
        assert translit_similarity('ЩЕРБАКОВ', 'SHCHERBAKOV') >= 0.85
        assert translit_similarity('ЩЕРБАКОВ', 'SCHERBAKOV') >= 0.85
        assert translit_similarity('ИВАНОВ', 'ПЕТРОВ') == 0.0
        assert translit_similarity('ИВАНОВ', 'SMIRNOV') < 0.5


def test_field_checks_integration_downgrades_ocr_error():
    """A genuine OCR corruption (GEN-1 impossible calendar date) downgrades to 'warn'."""
    ocr = _valid_intpassport_1997()
    # Impossible calendar date (GEN-1 mismatch) + 2018 blank year on 1997 blank
    ocr['Licence_number'] = '47 18 808660'
    ocr['Issue_date'] = '31.02.2003'
    fc = field_checks(ocr, 'INTPASSPORT_1997', today=TODAY)
    assert fc['Issue_date']['status'] == 'mismatch'
    assert any(c['id'] == 'GEN-1' and c['result'] == 'mismatch' for c in fc['Issue_date']['checks'])
    res = evaluate_authenticity(ocr, 'INTPASSPORT_1997', field_checks=fc, fms_codes=MINI_FMS, today=TODAY)
    assert res['checks']['series_era_triangle']['status'] == WARN


def test_read_spread_licence_numbers_reuses_primary_and_reads_opposite_page():
    """Pipeline._read_spread_licence_numbers splits candidates by canvas midpoint."""
    import numpy as np
    from document_processing.pipeline.pipeline import Pipeline

    class _StubWords:
        model_name = 'WordsDetector'

        def predict_transform(self, patch):
            return {'WordsDetector': {'warped_img': [patch]}}

    class _StubOCR:
        model_name = 'OCRCyrillic'

        def predict(self, patch):
            return {'OCRCyrillic': {'ocr_output': '18 21 759688'}}

        def fix_errors(self, field_type, text):
            return text

    p = Pipeline.__new__(Pipeline)
    p.results = PipelineResults()
    p.results._meta_results['OCR'] = {'Licence_number': '18 21 759688'}
    p.words_detector = _StubWords()
    p.ocr_cyr = _StubOCR()
    patch = np.zeros((20, 80, 3), dtype=np.uint8)
    canvas = np.zeros((1000, 700, 3), dtype=np.uint8)
    p._spread_licence_candidates = [
        {'is_primary': True, 'y_center': 250.0, 'conf': 0.95, 'patch': patch},
        {'is_primary': False, 'y_center': 750.0, 'conf': 0.88, 'patch': patch},
    ]

    got = p._read_spread_licence_numbers(canvas, 'INTPASSPORT_2011')
    assert got == {'page2': '18 21 759688', 'page3': '18 21 759688'}
    assert p.results._meta_results['SpreadLicenceNumbers'] == got

    # Same-page duplicates only -> returns None (not a two-page spread reading)
    p._spread_licence_candidates = [
        {'is_primary': True, 'y_center': 240.0, 'conf': 0.95, 'patch': patch},
        {'is_primary': False, 'y_center': 260.0, 'conf': 0.80, 'patch': patch},
    ]
    assert p._read_spread_licence_numbers(canvas, 'INTPASSPORT_2011') is None

    # Non-passport doc type -> returns None
    assert p._read_spread_licence_numbers(canvas, 'DL_2020') is None


def _mrz_cd(s: str) -> str:
    weights = (7, 3, 1)
    total = 0
    for i, ch in enumerate(s):
        if '0' <= ch <= '9':
            v = ord(ch) - ord('0')
        elif 'A' <= ch <= 'Z':
            v = ord(ch) - ord('A') + 10
        else:
            v = 0
        total += v * weights[i % 3]
    return str(total % 10)


def _make_intpassport_mrz(num10: str, dob_yymmdd: str = '950505', issue_yymmdd: str = '210413', fms: str = '340011') -> str:
    doc9 = num10[:3] + num10[4:]
    d4 = num10[3]
    cd_doc = _mrz_cd(doc9)
    cd_dob = _mrz_cd(dob_yymmdd)
    opt = f'{d4}{issue_yymmdd}{fms}<'
    cd_opt = _mrz_cd(opt)
    cd_comp = _mrz_cd(doc9 + cd_doc + dob_yymmdd + cd_dob + '<<<<<<<' + opt + cd_opt)
    line1 = 'PNRUSIVANOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<'
    line2 = f'{doc9}{cd_doc}RUS{dob_yymmdd}{cd_dob}M<<<<<<<{opt}{cd_opt}{cd_comp}'
    return f'{line1}\n{line2}'


class TestRedTeamStage1Regressions:
    def test_mrz_mismatch_does_not_swallow_suspect_on_spread_sex_or_okato(self):
        """P0: MRZ-2 / MRZ-7 disagreement proves forgery, never an OCR glare excuse."""
        ocr = _valid_intpassport_2011()
        ocr['Licence_number'] = '00 21 759688'
        ocr['MRZ'] = _make_intpassport_mrz('1821759688')
        fc = field_checks(ocr, 'INTPASSPORT_2011', today=TODAY)
        assert fc['Licence_number']['status'] == 'mismatch'
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            field_checks=fc,
            spread_numbers={'page2': '00 21 759688', 'page3': '18 21 999999'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['checks']['spread_numbers_match']['status'] == SUSPECT
        assert res['checks']['series_region_okato']['status'] == SUSPECT
        assert res['status'] == SUSPECT

        # External passport sex mismatch with MRZ-7 present must remain SUSPECT
        doc9 = '751234567'
        dob, exp = '950505', '300315'
        cd_d, cd_b, cd_e = _mrz_cd(doc9), _mrz_cd(dob), _mrz_cd(exp)
        cd_c = _mrz_cd(doc9 + cd_d + dob + cd_b + exp + cd_e + '<' * 14 + '0')
        ext_ocr = {
            'Licence_number': '75 1234567',
            'Issue_date': '15.03.2020',
            'Expiration_date': '15.03.2030',
            'Birth_date': '05.05.1995',
            'Sex_ru': 'М',
            'Sex_en': 'F',
            'MRZ': (
                'P<RUSIVANOV<<IVAN<<<<<<<<<<<<<<<<<<<<<<<<<<<\n'
                f'{doc9}{cd_d}RUS{dob}{cd_b}M{exp}{cd_e}<<<<<<<<<<<<<<0{cd_c}'
            ),
        }
        ext_fc = field_checks(ext_ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        ext_res = evaluate_authenticity(ext_ocr, 'EXTPASSPORTBIO_2007', field_checks=ext_fc, today=TODAY)
        assert ext_res['checks']['ext_sex_match']['status'] == SUSPECT

    def test_spread_numbers_checks_mrz_even_when_p2_and_p3_differ_by_one(self):
        """P1: valid MRZ catches forged spread even when p2 != p3 by 1 digit."""
        ocr = _valid_intpassport_2011()
        ocr['MRZ'] = _make_intpassport_mrz('4521999999')
        res = evaluate_authenticity(
            ocr, 'INTPASSPORT_2011',
            spread_numbers={'page2': '18 21 759688', 'page3': '18 21 759683'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res['checks']['spread_numbers_match']['status'] == SUSPECT

    def test_series_era_bounds_1997_and_future(self):
        ocr = _valid_intpassport_1997()
        ocr['Issue_date'] = '01.01.1950'
        res_old = evaluate_authenticity(ocr, 'INTPASSPORT_1997', fms_codes=MINI_FMS, today=TODAY)
        assert res_old['checks']['series_era_triangle']['status'] == SUSPECT

        ocr2 = _valid_intpassport_2011()
        ocr2['Licence_number'] = '18 35 759688'
        ocr2['Issue_date'] = '01.01.2035'
        res_fut = evaluate_authenticity(ocr2, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res_fut['checks']['series_era_triangle']['status'] == SUSPECT

    def test_issuer_homoglyph_and_agency_conflicts(self):
        ocr = _valid_intpassport_2011()
        ocr['Issue_date'] = '13.04.2022'
        # Latin 'M' and 'C' inside УФMC
        ocr['Issue_organization_ru'] = 'ОТДЕЛОМ УФMC РОССИИ ПО ГОР. МОСКВЕ'
        res_hom = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res_hom['checks']['issuer_era_consistent']['status'] == SUSPECT

        # Conflicting agencies УФМС + МВД -> WARN
        ocr['Issue_organization_ru'] = 'УФМС МВД РОССИИ ПО ГОР. МОСКВЕ'
        res_conf = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res_conf['checks']['issuer_era_consistent']['status'] == WARN

        # MVD + OVD after 2012 -> WARN
        ocr['Issue_organization_ru'] = 'ОВД ГУ МВД РОССИИ ПО ГОР. МОСКВЕ'
        res_mo = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=MINI_FMS, today=TODAY)
        assert res_mo['checks']['issuer_era_consistent']['status'] == WARN

    def test_fms_stemming_and_stopword_only_org(self):
        kras_fms = {'230-001': ('ГУ МВД РОССИИ ПО КРАСНОДАРСКОМУ КРАЮ',)}
        ocr = _valid_intpassport_2011()
        ocr['Issue_organisation_code'] = '230-001'
        ocr['Issue_organization_ru'] = 'ГУ МВД РОССИИ ПО КРАСНОЯРСКОМУ КРАЮ'
        res_city = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=kras_fms, today=TODAY)
        assert res_city['checks']['fms_code_lookup']['status'] == WARN

        ocr['Issue_organization_ru'] = 'ОТДЕЛОМ ПО ГОР.'
        res_empty = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=kras_fms, today=TODAY)
        assert res_empty['checks']['fms_code_lookup']['status'] == NOT_APPLICABLE

    def test_ext_exact_validity_span_and_homoglyph_sex(self):
        # 31.12.2020 -> 01.01.2030 has .year diff == 10, but actual span is ~9.0 years!
        ocr = {
            'Licence_number': '75 1234567',
            'Issue_date': '31.12.2020',
            'Expiration_date': '01.01.2030',
            'Sex_ru': 'M',  # Latin homoglyph M vs F -> still SUSPECT
            'Sex_en': 'F',
        }
        res = evaluate_authenticity(ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        assert res['checks']['ext_series_type_match']['status'] == SUSPECT
        assert res['checks']['ext_sex_match']['status'] == SUSPECT

    def test_dl_cyrillic_categories_region_00_and_future_date(self):
        ocr = {
            'Licence_number': '00 10 348011',
            'Issue_date': '04.07.2029',
            'Expiration_date': '04.07.2039',
            'Issue_organisation_code': '0001',
            'Driver_class': 'В В1 С М',  # Cyrillic lookalikes for B B1 C M
        }
        res = evaluate_authenticity(ocr, 'DL_2020', today=TODAY)
        assert res['checks']['dl_categories_valid']['status'] == OK
        assert res['checks']['dl_region_match']['status'] == WARN
        assert res['checks']['dl_era_consistent']['status'] == SUSPECT

    def test_translit_ks_x_and_cross_script_injection(self):
        assert translit_similarity('АЛЕКС', 'ALEKS') == 1.0
        assert translit_similarity('МАКС', 'MAX') == 1.0
        assert translit_similarity('ИВАНОВ PETROV', 'IVANOV ПЕТРОВ') < 0.65

    def test_n1_field_checks_result_key_gen2_mrz9_and_pass1_do_not_swallow_suspect(self):
        """Round-6 N1: real field_checks ('result' key), GEN-2, MRZ-9 and PASS-1 must not hide SUSPECT."""
        # N1a: Issue_date=2005 with valid 2011 MRZ -> GEN-1='ok', GEN-2='ok', MRZ-5='mismatch'
        ocr = _valid_intpassport_2011()
        ocr['Issue_date'] = '15.08.2005'
        ocr['MRZ'] = _make_intpassport_mrz('1821759688', issue_yymmdd='210413')
        fc = field_checks(ocr, 'INTPASSPORT_2011', today=TODAY)
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', field_checks=fc, fms_codes=MINI_FMS, today=TODAY)
        assert res['checks']['series_era_triangle']['status'] == SUSPECT

        # N1a (issuer): OVD in 2020 with valid MRZ stays SUSPECT
        ocr_ovd = _valid_intpassport_2011()
        ocr_ovd['Issue_date'] = '15.08.2020'
        ocr_ovd['Issue_organization_ru'] = 'ОВД РАЙОНА СОКОЛ'
        ocr_ovd['MRZ'] = _make_intpassport_mrz('1821759688', issue_yymmdd='210413')
        fc_ovd = field_checks(ocr_ovd, 'INTPASSPORT_2011', today=TODAY)
        res_ovd = evaluate_authenticity(ocr_ovd, 'INTPASSPORT_2011', field_checks=fc_ovd, fms_codes=MINI_FMS, today=TODAY)
        assert res_ovd['checks']['issuer_era_consistent']['status'] == SUSPECT

        # N1a (ext): 9y1d validity with real field_checks stays SUSPECT
        ext_ocr = {
            'Licence_number': '75 1234567',
            'Issue_date': '31.12.2020',
            'Expiration_date': '01.01.2030',
            'Sex_ru': 'М',
            'Sex_en': 'M',
        }
        ext_fc = field_checks(ext_ocr, 'EXTPASSPORTBIO_2007', today=TODAY)
        ext_res = evaluate_authenticity(ext_ocr, 'EXTPASSPORTBIO_2007', field_checks=ext_fc, today=TODAY)
        assert ext_res['checks']['ext_series_type_match']['status'] == SUSPECT

        # N1b: Future Issue_date (GEN-2='mismatch') stays SUSPECT on passport and DL
        ocr_fut = _valid_intpassport_2011()
        ocr_fut['Licence_number'] = '45 99 123456'
        ocr_fut['Issue_date'] = '15.08.2099'
        fc_fut = field_checks(ocr_fut, 'INTPASSPORT_2011', today=TODAY)
        res_fut = evaluate_authenticity(ocr_fut, 'INTPASSPORT_2011', field_checks=fc_fut, fms_codes=MINI_FMS, today=TODAY)
        assert res_fut['checks']['series_era_triangle']['status'] == SUSPECT

        dl_fut = {'Licence_number': '99 10 348011', 'Issue_date': '15.08.2099', 'Expiration_date': '15.08.2109'}
        dl_fc = field_checks(dl_fut, 'DL_2020', today=TODAY)
        dl_res = evaluate_authenticity(dl_fut, 'DL_2020', field_checks=dl_fc, today=TODAY)
        assert dl_res['checks']['dl_era_consistent']['status'] == SUSPECT

        # N1c: Corrupted line-1 char (MRZ-9) must NOT hide conflict with valid line-2 MRZ
        ocr_mrz9 = _valid_intpassport_2011()
        ocr_mrz9['Licence_number'] = '45 11 999999'
        l1, l2 = _make_intpassport_mrz('4511123456').split('\n')
        ocr_mrz9['MRZ'] = f'{l1[:-1]}0\n{l2}'
        fc_mrz9 = field_checks(ocr_mrz9, 'INTPASSPORT_2011', today=TODAY)
        res_mrz9 = evaluate_authenticity(
            ocr_mrz9, 'INTPASSPORT_2011',
            field_checks=fc_mrz9,
            spread_numbers={'page2': '45 11 999999', 'page3': '45 11 999999'},
            fms_codes=MINI_FMS, today=TODAY,
        )
        assert res_mrz9['checks']['spread_numbers_match']['status'] == SUSPECT

        # N1d: Dropped space (PASS-1) must NOT hide impossible 1999 series on 2011 blank
        ocr_sp = _valid_intpassport_2011()
        ocr_sp['Licence_number'] = '4599 123456'
        fc_sp = field_checks(ocr_sp, 'INTPASSPORT_2011', today=TODAY)
        res_sp = evaluate_authenticity(ocr_sp, 'INTPASSPORT_2011', field_checks=fc_sp, fms_codes=MINI_FMS, today=TODAY)
        assert res_sp['checks']['series_era_triangle']['status'] == SUSPECT

    def test_n7_blank_year_before_1997_without_issue_date_is_suspect(self):
        """Round-6 N7: series year < 1997 without Issue_date must still be SUSPECT."""
        res = evaluate_authenticity({'Licence_number': '45 80 123456'}, 'INTPASSPORT_1997', today=TODAY)
        assert res['checks']['series_era_triangle']['status'] == SUSPECT

    def test_n9_fms_stopwords_exclude_generic_gorod_milicia(self):
        """Round-6 N9: boilerplate ГОРОД / МИЛИЦИИ / ПОСЕЛКОВЫМ must not match wrong region."""
        fms = {'230-001': ('ОТДЕЛОМ МИЛИЦИИ ГОРОД СОЧИ',)}
        ocr = _valid_intpassport_2011()
        ocr['Issue_organisation_code'] = '230-001'
        ocr['Issue_organization_ru'] = 'ОТДЕЛОМ МИЛИЦИИ ГОРОД МУРМАНСК'
        res = evaluate_authenticity(ocr, 'INTPASSPORT_2011', fms_codes=fms, today=TODAY)
        assert res['checks']['fms_code_lookup']['status'] == WARN
