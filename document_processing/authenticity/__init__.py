"""Document authenticity, consistency checks and barcode cross-validation.

See ``docs/plan-document-authenticity.md`` for scope, contract and limitations.
"""
from .barcode import (
    barcode_decoder_available,
    check_dl_barcode_internal,
    cross_check_birthcert_qr,
    cross_check_dl_sides,
    decode_birthcert_qr,
    decode_dl_pdf417,
    merge_authenticity_check,
    parse_birthcert_qr,
    parse_dl_pdf417,
)
from .checks import (
    CLEAN,
    DEFAULT_AUTHENTICITY_MODE,
    NOT_APPLICABLE,
    OK,
    REVIEW,
    SUSPECT,
    UNAVAILABLE,
    VALID_AUTHENTICITY_MODES,
    WARN,
    evaluate_authenticity,
    normalize_authenticity_mode,
)
from .visual import (
    check_carrier_spoofing,
    check_ghost_photo_present,
    check_grayscale_copy,
    check_guilloche_integrity,
    check_photo_red_pattern,
    evaluate_visual_authenticity,
)

__all__ = [
    'CLEAN',
    'DEFAULT_AUTHENTICITY_MODE',
    'NOT_APPLICABLE',
    'OK',
    'REVIEW',
    'SUSPECT',
    'UNAVAILABLE',
    'VALID_AUTHENTICITY_MODES',
    'WARN',
    'barcode_decoder_available',
    'check_carrier_spoofing',
    'check_dl_barcode_internal',
    'check_ghost_photo_present',
    'check_grayscale_copy',
    'check_guilloche_integrity',
    'check_photo_red_pattern',
    'cross_check_birthcert_qr',
    'cross_check_dl_sides',
    'decode_birthcert_qr',
    'decode_dl_pdf417',
    'evaluate_authenticity',
    'evaluate_visual_authenticity',
    'merge_authenticity_check',
    'normalize_authenticity_mode',
    'parse_birthcert_qr',
    'parse_dl_pdf417',
]
