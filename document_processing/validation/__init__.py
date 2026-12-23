"""Field validation over OCR results (see docs/validation-checks.md).

Recognition-quality checks, not authenticity checks: a failing hard check means
the text was almost certainly misread.
"""
from .fields import field_checks
from .mrz import check_digit, cross_check, parse_mrz, validate, validate_mrz
from .visa_mrz import cross_check_visa, is_visa_zone, parse_visa_mrz, validate_visa_mrz

__all__ = ['check_digit', 'cross_check', 'cross_check_visa', 'field_checks', 'is_visa_zone',
           'parse_mrz', 'parse_visa_mrz', 'validate', 'validate_mrz', 'validate_visa_mrz']
