"""Stage 2 barcode decoding, parsing and cross-validation (PDF417 on DLBACK, QR on BIRTHCERT_2018).

Uses ``zxing-cpp`` (Apache-2.0) as an optional runtime dependency. When
``zxing-cpp`` is not installed, decoding helpers return ``None`` and checks
degrade cleanly to ``not_applicable`` without raising at import or runtime.

Formats confirmed on 100 real ``DLBACK_ALL`` training photos and ``SynDocsGen``:
- ``b64_utf8_pipe``: Base64-encoded UTF-8 string with 10 ``|``-separated fields
  (dominant live Russian GIBDD format: 23/25 decoded real cards).
- ``b64_cp1251_pipe``: Base64-encoded Windows-1251 string with the same 10 fields
  (seen on older/regional live cards: 1/25).
- ``raw_pipe`` / ``raw_cp1251_pipe``: unencoded ``|``-separated 10-field string
  (used by ``SynDocsGen/forms/dlback_all`` and some test generators).
- ``binary_unparsed``: opaque binary payload (seen on 1/25 live cards, 74 bytes);
  reported safely without crashing or leaking raw binary bytes into JSON.

QR format on ``BIRTHCERT_2018`` (Order 167/2018, check ``BC-5``):
``|act_number|act_date|zags_code|series|number|`` (leading/trailing pipes optional).
"""
from __future__ import annotations

import base64
import binascii
import re
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np

from ..pipeline.dates import canonical_date
from ..validation.fields import MISMATCH as FIELD_MISMATCH
from .dictionaries import DL_VALID_CATEGORIES, normalize_cyr_homoglyphs

OK = 'ok'
WARN = 'warn'
SUSPECT = 'suspect'
NOT_APPLICABLE = 'not_applicable'

_MAX_BARCODE_TEXT_LEN = 4096
_MAX_TAIL_LEN = 128
_PLAUSIBLE_GIBDD_BINARY_MIN = 64
_PLAUSIBLE_GIBDD_BINARY_MAX = 512

# Cyrillic lookalikes occasionally read by OCR in Latin driving-licence category tokens.
_CAT_CYR_TO_LAT = str.maketrans({
    'А': 'A', 'В': 'B', 'С': 'C', 'Е': 'E', 'М': 'M', 'Т': 'T', 'Н': 'H',
    'а': 'a', 'в': 'b', 'с': 'c', 'е': 'e', 'м': 'm', 'т': 't', 'н': 'h',
})

_VALID_CATS_UPPER = frozenset(c.upper() for c in DL_VALID_CATEGORIES)


def _get_zxing():
    """Lazy import of optional ``zxingcpp`` binding; ``None`` if unavailable."""
    try:
        import zxingcpp  # type: ignore[import-not-found]
        return zxingcpp
    except ImportError:
        return None


def barcode_decoder_available() -> bool:
    """True when the optional ``zxing-cpp`` backend is importable."""
    return _get_zxing() is not None


def _digits(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ''
    return re.sub(r'\D', '', text, flags=re.ASCII)


def _format_dl_number(digits10: str) -> str:
    if len(digits10) == 10:
        return f'{digits10[:2]} {digits10[2:4]} {digits10[4:]}'
    return digits10


def _parse_yyyymmdd(token: str) -> Optional[str]:
    d = _digits(token)
    if len(d) != 8:
        return None
    try:
        parsed = date(int(d[:4]), int(d[4:6]), int(d[6:8]))
    except ValueError:
        return None
    if not (1900 <= parsed.year <= 2100):
        return None
    return parsed.strftime('%d.%m.%Y')


def _parse_ddmmyyyy(token: str) -> Optional[date]:
    if not token:
        return None
    m = re.fullmatch(r'(\d{2})\.(\d{2})\.(\d{4})', token.strip())
    if not m:
        return None
    try:
        return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


def _parse_categories(raw: str) -> List[str]:
    if not raw:
        return []
    tokens = [t.strip() for t in re.split(r'[\s,;/]+', raw.strip()) if t.strip()]
    out: List[str] = []
    for tok in tokens:
        norm = tok.translate(_CAT_CYR_TO_LAT).upper()
        # Canonical mixed-case spelling for Tm / Tb when matching DL_VALID_CATEGORIES
        if norm == 'TM':
            norm = 'Tm'
        elif norm == 'TB':
            norm = 'Tb'
        if norm not in out:
            out.append(norm)
    return out


def _normalize_name(text: Optional[str]) -> str:
    if not isinstance(text, str):
        return ''
    cleaned = normalize_cyr_homoglyphs(text.replace('\x00', '').strip().upper()).replace('Ё', 'Е')
    cleaned = re.sub(r'[\s\-]+', ' ', cleaned)
    cleaned = re.sub(r'[^А-ЯA-Z0-9 ]+', '', cleaned)
    return cleaned.strip()


def _years_span_matches(issue: date, expiry: date, expected_years: int, tolerance_days: int = 3) -> bool:
    try:
        target = date(issue.year + expected_years, issue.month, issue.day)
    except ValueError:
        target = date(issue.year + expected_years, issue.month, 28)
    return abs((expiry - target).days) <= tolerance_days


def _sanitize_text(text: Optional[str], max_len: int = _MAX_BARCODE_TEXT_LEN) -> str:
    cleaned = (text or '').replace('\x00', '').strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


def _parse_dl_pipe_string(text: str) -> Optional[Dict[str, Any]]:
    """Parse a 9..10-field ``|``-delimited Russian DL PDF417 payload string."""
    if not text or '|' not in text:
        return None
    cleaned = _sanitize_text(text)
    parts = [p.strip() for p in cleaned.split('|')]
    if len(parts) < 9:
        return None

    # Field 0 must look like a licence number (digits/spaces/hyphens only), not arbitrary text with 10 digits.
    if not re.fullmatch(r'[\d\s\-]+', parts[0]):
        return None
    num_digits = _digits(parts[0])
    if len(num_digits) != 10:
        return None

    issue_date = _parse_yyyymmdd(parts[1])
    expiration_date = _parse_yyyymmdd(parts[2])
    birth_date = _parse_yyyymmdd(parts[6])
    # Require at least two valid YYYYMMDD dates to rule out random pipe strings.
    if sum(d is not None for d in (issue_date, expiration_date, birth_date)) < 2:
        return None

    last_name = parts[3].upper()
    first_name = parts[4].upper()
    middle_name = parts[5].upper()
    categories = _parse_categories(parts[7])
    gibdd_code = _digits(parts[8])
    tail = parts[9][:_MAX_TAIL_LEN] if len(parts) >= 10 else ''

    return {
        'licence_number': _format_dl_number(num_digits),
        'licence_number_digits': num_digits,
        'issue_date': issue_date,
        'expiration_date': expiration_date,
        'last_name': last_name,
        'first_name': first_name,
        'middle_name': middle_name,
        'birth_date': birth_date,
        'categories': categories,
        'gibdd_code': gibdd_code or None,
        'tail': tail or None,
    }


def _try_b64_decode(candidate: str) -> Optional[bytes]:
    compact = re.sub(r'\s+', '', (candidate or '').replace('\x00', ''))
    if len(compact) < 20 or len(compact) > _MAX_BARCODE_TEXT_LEN:
        return None
    if not re.fullmatch(r'[A-Za-z0-9+/=_-]+', compact):
        return None
    # Normalize URL-safe Base64 ('-', '_') to standard alphabet before strict decoding.
    std = compact.replace('-', '+').replace('_', '/')
    pad = (-len(std)) % 4
    padded = std + ('=' * pad)
    try:
        return base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return None


def parse_dl_pdf417(
    raw_bytes: Optional[bytes] = None,
    raw_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Decode and parse Russian driving-licence PDF417 payload bytes/text.

    Supports ``raw_pipe``, ``b64_utf8_pipe``, ``b64_cp1251_pipe``,
    ``raw_cp1251_pipe``, and safe ``binary_unparsed`` fallback.
    """
    text = _sanitize_text(raw_text)
    payload_bytes = bytes(raw_bytes) if raw_bytes is not None else text.encode('utf-8', errors='ignore')
    byte_length = len(payload_bytes)

    # 1. Direct UTF-8 / string pipe format (e.g. SynDocsGen)
    if text and '|' in text:
        parsed = _parse_dl_pipe_string(text)
        if parsed is not None:
            return {
                'format': 'PDF417',
                'encoding': 'raw_pipe',
                'raw_text': text,
                'byte_length': byte_length,
                'parsed': parsed,
            }

    # 2. Base64-encoded pipe payload (live Russian GIBDD cards: UTF-8 or CP1251)
    b64_source = text
    if not b64_source and payload_bytes:
        try:
            b64_source = _sanitize_text(payload_bytes.decode('ascii'))
        except UnicodeDecodeError:
            b64_source = ''

    decoded_b64 = _try_b64_decode(b64_source)
    if decoded_b64:
        for codec, enc_name in (('utf-8', 'b64_utf8_pipe'), ('cp1251', 'b64_cp1251_pipe')):
            try:
                decoded_text = decoded_b64.decode(codec)
            except UnicodeDecodeError:
                continue
            parsed = _parse_dl_pipe_string(decoded_text)
            if parsed is not None:
                return {
                    'format': 'PDF417',
                    'encoding': enc_name,
                    'raw_text': _sanitize_text(decoded_text),
                    'byte_length': byte_length,
                    'parsed': parsed,
                }

    # 3. Direct CP1251 bytes with pipe delimiter
    if payload_bytes and b'|' in payload_bytes:
        for codec, enc_name in (('utf-8', 'raw_pipe'), ('cp1251', 'raw_cp1251_pipe')):
            try:
                decoded_text = payload_bytes.decode(codec)
            except UnicodeDecodeError:
                continue
            parsed = _parse_dl_pipe_string(decoded_text)
            if parsed is not None:
                return {
                    'format': 'PDF417',
                    'encoding': enc_name,
                    'raw_text': _sanitize_text(decoded_text),
                    'byte_length': byte_length,
                    'parsed': parsed,
                }

    # 4. Unparsed payload: distinguish genuine opaque binary GIBDD packets
    #    (non-printable/high-bit bytes present) from plain printable ASCII garbage.
    non_printable = sum(1 for b in payload_bytes if b < 32 or b >= 127)
    if non_printable >= 4:
        return {
            'format': 'PDF417',
            'encoding': 'binary_unparsed',
            'raw_text': None,
            'byte_length': byte_length,
            'parsed': None,
        }
    return {
        'format': 'PDF417',
        'encoding': 'text_unparsed',
        'raw_text': _sanitize_text(text) or None,
        'byte_length': byte_length,
        'parsed': None,
    }


def parse_birthcert_qr(raw_text: Optional[str]) -> Dict[str, Any]:
    """Parse ``BIRTHCERT_2018`` QR code (Order 167/2018, check ``BC-5``).

    Expected pipe structure: ``|act_number|act_date|zags_code|series|number|``
    (leading/trailing ``|`` optional).
    """
    text = _sanitize_text(raw_text)
    byte_length = len(text.encode('utf-8', errors='ignore'))
    trimmed = text.strip('|')
    parts = [p.strip() for p in trimmed.split('|')] if trimmed else []

    if len(parts) >= 5:
        act_number = _digits(parts[0])
        act_date = canonical_date('Act_date', parts[1]) if parts[1] else None
        if act_date is None and re.fullmatch(r'\d{4}-\d{2}-\d{2}', parts[1]):
            y, m, d = parts[1].split('-')
            act_date = canonical_date('Act_date', f'{d}.{m}.{y}')
        zags_code = _digits(parts[2])
        series = parts[3].strip()
        number = _digits(parts[4])

        if len(act_number) >= 15 and act_date is not None and len(number) >= 5:
            return {
                'format': 'QRCode',
                'encoding': 'birthcert_pipe',
                'raw_text': text,
                'byte_length': byte_length,
                'parsed': {
                    'act_number': act_number,
                    'act_date': act_date,
                    'zags_code': zags_code or None,
                    'series': series or None,
                    'number': number,
                },
            }

    return {
        'format': 'QRCode',
        'encoding': 'text_unparsed',
        'raw_text': text or None,
        'byte_length': byte_length,
        'parsed': None,
    }


# ── Image preprocessing & decoding ladders ────────────────────────────────────

def _to_gray(img: np.ndarray) -> Optional[np.ndarray]:
    if img is None or not isinstance(img, np.ndarray) or img.size == 0:
        return None
    if img.ndim == 2:
        return np.ascontiguousarray(img, dtype=np.uint8)
    if img.ndim == 3 and img.shape[2] >= 3:
        # Pipeline canvases are RGB; grayscale conversion is channel-order tolerant
        # for high-contrast black-on-light barcodes.
        return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
    return None


def _enhance_barcode_gray(gray: np.ndarray) -> np.ndarray:
    """Gentle local contrast + unsharp mask to recover glare/soft-focus PDF417 bars."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    blur = cv2.GaussianBlur(eq, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(eq, 1.5, blur, -0.5, 0)


def _rotate_small(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """Apply a small in-plane deskew rotation (degrees) around the crop center."""
    h, w = gray.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def _sharpen_pdf417_bars(
    gray: np.ndarray,
    *,
    pad: int = 40,
    vertical_ksize: int = 3,
    sigma_x: float = 1.8,
    alpha: float = 2.5,
) -> np.ndarray:
    """1D bar-aware sharpening for horizontal PDF417 rows (vertical bars).

    Smooths sensor/JPEG noise along the bar axis (Y) while applying an unsharp
    mask strictly perpendicular to the bars (X), plus a white quiet-zone border.
    """
    padded = cv2.copyMakeBorder(
        gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
    ) if pad > 0 else gray
    vden = cv2.GaussianBlur(padded, (1, vertical_ksize), 0)
    blur_x = cv2.GaussianBlur(vden, (0, 0), sigmaX=sigma_x, sigmaY=0.1)
    return cv2.addWeighted(vden, alpha, blur_x, 1.0 - alpha, 0)


def _map_position_to_canvas(
    position: Any,
    *,
    x_off: int,
    y_off: int,
    scale: float,
    rot_code: Optional[int],
    crop_w: int,
    crop_h: int,
    canvas_w: int,
    canvas_h: int,
    pad: int = 0,
) -> Optional[List[List[int]]]:
    """Map zxing ``Position`` corners from transformed crop back to canvas pixels."""
    if position is None:
        return None
    try:
        pts = [
            (float(position.top_left.x), float(position.top_left.y)),
            (float(position.top_right.x), float(position.top_right.y)),
            (float(position.bottom_right.x), float(position.bottom_right.y)),
            (float(position.bottom_left.x), float(position.bottom_left.y)),
        ]
    except AttributeError:
        return None

    mapped: List[List[int]] = []
    for px, py in pts:
        rx = (px - pad) / scale
        ry = (py - pad) / scale
        if rot_code == cv2.ROTATE_90_CLOCKWISE:
            cx, cy = ry, (crop_h - 1) - rx
        elif rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
            cx, cy = (crop_w - 1) - ry, rx
        else:
            cx, cy = rx, ry
        gx = int(round(min(max(cx + x_off, 0.0), float(canvas_w - 1))))
        gy = int(round(min(max(cy + y_off, 0.0), float(canvas_h - 1))))
        mapped.append([gx, gy])
    return mapped


def _run_zxing(
    gray: np.ndarray,
    zx,
    fmt,
    *,
    try_rotate: bool = True,
    binarizer=None,
) -> List[Any]:
    kwargs: Dict[str, Any] = {
        'formats': fmt,
        'try_rotate': try_rotate,
        'try_downscale': True,
    }
    if binarizer is not None:
        kwargs['binarizer'] = binarizer
    try:
        return zx.read_barcodes(gray, **kwargs)
    except Exception:
        return []


def decode_dl_pdf417(canvas: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Locate and decode the vertical PDF417 barcode on a rectified ``DLBACK_ALL`` canvas.

    Uses a fast-first decoding ladder:
    1. Left vertical strip (38% width) rotated 90° CW / CCW;
    2. Left strip 2x upscaled (bicubic) + optional CLAHE/sharpen;
    3. Full canvas (0°, 90° CW, 90° CCW);
    4. Right vertical strip (for 180°-inverted backs) + full 2x enhanced fallback.

    Returns a JSON-serializable dict or ``None`` when ``zxing-cpp`` is absent or
    no PDF417 barcode could be decoded.
    """
    zx = _get_zxing()
    if zx is None:
        return None
    gray = _to_gray(canvas)
    if gray is None or gray.shape[0] < 40 or gray.shape[1] < 40:
        return None

    h, w = gray.shape[:2]
    fmt = zx.BarcodeFormat.PDF417
    strip_w = max(40, int(round(w * 0.38)))
    left_crop = gray[:, :strip_w]
    right_x0 = max(0, w - strip_w)
    right_crop = gray[:, right_x0:]

    # Each step: (name, crop, x_off, y_off, rot_code, scale, enhance_mode, tilt_deg)
    # enhance_mode: None | 'clahe' | 'sharp1d_2x' | 'sharp1d_3x'
    steps: List[Tuple[str, np.ndarray, int, int, Optional[int], float, Optional[str], float]] = [
        ('left_strip_rot90cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 1.0, None, 0.0),
        ('left_strip_rot90ccw', left_crop, 0, 0, cv2.ROTATE_90_COUNTERCLOCKWISE, 1.0, None, 0.0),
        ('left_strip_2x_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, None, 0.0),
        ('left_strip_2x_clahe_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, 'clahe', 0.0),
        ('left_strip_2x_1dsharp_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, 'sharp1d_2x', 0.0),
        ('left_strip_2x_tilt_m2_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, None, -2.0),
        ('left_strip_2x_tilt_p2_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, None, 2.0),
        ('left_strip_2x_ccw', left_crop, 0, 0, cv2.ROTATE_90_COUNTERCLOCKWISE, 2.0, 'clahe', 0.0),
    ]
    if max(left_crop.shape[:2]) < 1500:
        steps.append(('left_strip_3x_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 3.0, None, 0.0))
        steps.append(('left_strip_3x_clahe_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 3.0, 'clahe', 0.0))
        steps.append(('left_strip_3x_1dsharp_cw', left_crop, 0, 0, cv2.ROTATE_90_CLOCKWISE, 3.0, 'sharp1d_3x', 0.0))
    steps.extend([
        ('right_strip_1x_ccw', right_crop, right_x0, 0, cv2.ROTATE_90_COUNTERCLOCKWISE, 1.0, None, 0.0),
        ('right_strip_1x_cw', right_crop, right_x0, 0, cv2.ROTATE_90_CLOCKWISE, 1.0, None, 0.0),
        ('full_rot0', gray, 0, 0, None, 1.0, None, 0.0),
        ('full_rot90cw', gray, 0, 0, cv2.ROTATE_90_CLOCKWISE, 1.0, None, 0.0),
        ('full_rot90ccw', gray, 0, 0, cv2.ROTATE_90_COUNTERCLOCKWISE, 1.0, None, 0.0),
        ('right_strip_2x_ccw', right_crop, right_x0, 0, cv2.ROTATE_90_COUNTERCLOCKWISE, 2.0, None, 0.0),
        ('right_strip_2x_cw', right_crop, right_x0, 0, cv2.ROTATE_90_CLOCKWISE, 2.0, 'clahe', 0.0),
    ])

    best: Optional[Dict[str, Any]] = None
    best_from_left = False
    fallback_binary: Optional[Dict[str, Any]] = None
    seen_payloads: set[Tuple[str, bytes]] = set()

    for name, crop, x_off, y_off, rot_code, scale, enhance_mode, tilt_deg in steps:
        # Once a parsed barcode is found in the left strip, skip remaining heavy
        # left/full/2x steps and run only the fast 1x right-strip checks (~1-2 ms)
        # to catch a second conflicting PDF417 planted on the opposite edge.
        if best is not None:
            if not best_from_left:
                break
            if name not in ('right_strip_1x_ccw', 'right_strip_1x_cw'):
                if name.startswith('left_strip_'):
                    continue
                break
        ch, cw = crop.shape[:2]
        work = cv2.rotate(crop, rot_code) if rot_code is not None else crop
        eff_scale = scale
        if scale > 1.0 and max(work.shape[:2]) * scale <= 4600:
            work = cv2.resize(
                work,
                (int(round(work.shape[1] * scale)), int(round(work.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            eff_scale = 1.0
        pad = 0
        if enhance_mode == 'clahe':
            work = _enhance_barcode_gray(work)
        elif enhance_mode == 'sharp1d_2x':
            pad = 40
            work = _sharpen_pdf417_bars(work, pad=pad, vertical_ksize=3, sigma_x=1.8, alpha=2.5)
        elif enhance_mode == 'sharp1d_3x':
            pad = 48
            work = _sharpen_pdf417_bars(work, pad=pad, vertical_ksize=5, sigma_x=2.2, alpha=2.8)
        if tilt_deg:
            work = _rotate_small(work, tilt_deg)

        hits = _run_zxing(
            work,
            zx,
            fmt,
            try_rotate=(rot_code is None),
        )
        if not hits:
            continue

        for hit in hits:
            raw_bytes = getattr(hit, 'bytes', None)
            raw_text = getattr(hit, 'text', None)
            key = (raw_text or '', bytes(raw_bytes or b''))
            seen_payloads.add(key)
            if best is not None:
                continue
            result = parse_dl_pdf417(raw_bytes=raw_bytes, raw_text=raw_text)
            result['position'] = _map_position_to_canvas(
                getattr(hit, 'position', None),
                x_off=x_off,
                y_off=y_off,
                scale=eff_scale,
                rot_code=rot_code,
                crop_w=cw,
                crop_h=ch,
                canvas_w=w,
                canvas_h=h,
                pad=pad,
            )
            result['strategy'] = name
            if result['parsed'] is not None:
                best = result
                best_from_left = name.startswith('left_strip_')
            elif fallback_binary is None:
                fallback_binary = result

    chosen = best or fallback_binary
    if chosen is not None and len(seen_payloads) > 1:
        chosen['conflicting_barcodes'] = True
    return chosen


def decode_birthcert_qr(canvas: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Locate and decode the QR code on a rectified ``BIRTHCERT_2018`` canvas.

    Order 167/2018 prints the EGR ZAGS QR code in the **top-left** corner;
    top-right is also checked as a secondary location (and if both corners carry
    different QR codes, ``conflicting_barcodes=True`` is flagged).
    """
    zx = _get_zxing()
    if zx is None:
        return None
    gray = _to_gray(canvas)
    if gray is None or gray.shape[0] < 40 or gray.shape[1] < 40:
        return None

    h, w = gray.shape[:2]
    fmt = zx.BarcodeFormat.QRCode
    tl_x1 = max(40, int(round(w * 0.45)))
    tl_y1 = max(40, int(round(h * 0.42)))
    top_left = gray[:tl_y1, :tl_x1]

    tr_x0 = int(round(w * 0.55))
    top_right = gray[:tl_y1, tr_x0:]

    steps: List[Tuple[str, np.ndarray, int, int, float, bool]] = [
        ('top_left_1x', top_left, 0, 0, 1.0, False),
        ('top_left_2x_clahe', top_left, 0, 0, 2.0, True),
        ('top_right_1x', top_right, tr_x0, 0, 1.0, False),
        ('top_right_2x_clahe', top_right, tr_x0, 0, 2.0, True),
        ('full_1x', gray, 0, 0, 1.0, False),
    ]
    if max(h, w) <= 1600:
        steps.append(('full_2x', gray, 0, 0, 2.0, False))

    best: Optional[Dict[str, Any]] = None
    fallback: Optional[Dict[str, Any]] = None
    seen_texts: set[str] = set()

    for name, crop, x_off, y_off, scale, enhance in steps:
        # Once we have a parsed result, skip expensive 2x upscaled passes but
        # still run the fast 1x passes (top_right_1x and full_1x) so a second
        # conflicting QR anywhere on the document is always detected.
        if best is not None:
            if scale > 1.0:
                continue
            if name not in ('top_right_1x', 'full_1x'):
                continue
        ch, cw = crop.shape[:2]
        work = crop
        eff_scale = scale
        if scale > 1.0 and max(work.shape[:2]) < 3200:
            work = cv2.resize(
                work,
                (int(round(work.shape[1] * scale)), int(round(work.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            eff_scale = 1.0
        if enhance:
            work = _enhance_barcode_gray(work)

        hits = _run_zxing(work, zx, fmt, try_rotate=True)
        if not hits:
            continue

        for hit in hits:
            raw_text = _sanitize_text(getattr(hit, 'text', None))
            if raw_text:
                seen_texts.add(raw_text)
            if best is not None:
                continue
            result = parse_birthcert_qr(raw_text)
            result['position'] = _map_position_to_canvas(
                getattr(hit, 'position', None),
                x_off=x_off,
                y_off=y_off,
                scale=eff_scale,
                rot_code=None,
                crop_w=cw,
                crop_h=ch,
                canvas_w=w,
                canvas_h=h,
            )
            result['strategy'] = name
            if result['parsed'] is not None:
                best = result
            elif fallback is None:
                fallback = result

    chosen = best or fallback
    if chosen is not None and len(seen_texts) > 1:
        chosen['conflicting_barcodes'] = True
    return chosen


# ── Authenticity checks & cross-validation ────────────────────────────────────

def _entry(
    status: str,
    reason: Optional[str] = None,
    *,
    score: Optional[float] = None,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {'status': status}
    if score is not None:
        out['score'] = round(float(score), 4)
    if reason is not None:
        out['reason'] = reason
    if detail is not None:
        out['detail'] = detail
    return out


_BARCODE_OCR_GARBLE_IDS = frozenset({'MRZ-1', 'GEN-1', 'PASS-4'})


def _field_has_ocr_mismatch(field_checks: Optional[Mapping[str, Any]], field_name: str) -> bool:
    if not field_checks:
        return False
    entry = field_checks.get(field_name)
    if not isinstance(entry, Mapping) or entry.get('status') != FIELD_MISMATCH:
        return False
    checks_list = entry.get('checks')
    if not checks_list:
        return True
    failed_ids = {
        str(c.get('id'))
        for c in checks_list
        if isinstance(c, Mapping) and (
            c.get('result') == FIELD_MISMATCH
            if 'result' in c
            else c.get('agrees') is False
        )
    }
    return bool(failed_ids & _BARCODE_OCR_GARBLE_IDS)


def check_dl_barcode_internal(barcode: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Standalone authenticity check for ``DLBACK_ALL`` PDF417 integrity."""
    if not barcode:
        if not barcode_decoder_available():
            return _entry(NOT_APPLICABLE, 'декодер zxing-cpp не установлен')
        return _entry(NOT_APPLICABLE, 'штрихкод PDF417 на обороте не распознан')

    if barcode.get('conflicting_barcodes'):
        return _entry(
            SUSPECT,
            'на документе обнаружено несколько конфликтующих штрихкодов PDF417',
            detail={'conflicting_barcodes': True, 'strategy': barcode.get('strategy')},
        )

    encoding = barcode.get('encoding')
    parsed = barcode.get('parsed')
    if not isinstance(parsed, Mapping):
        blen = int(barcode.get('byte_length') or 0)
        if encoding == 'binary_unparsed' and _PLAUSIBLE_GIBDD_BINARY_MIN <= blen <= _PLAUSIBLE_GIBDD_BINARY_MAX:
            return _entry(
                NOT_APPLICABLE,
                f'PDF417 считан ({encoding}, {blen} Б), бинарный формат ГИБДД',
                detail={'encoding': encoding, 'byte_length': blen},
            )
        return _entry(
            WARN,
            f'PDF417 содержит нестандартную нагрузку ({encoding}, {blen} Б)',
            detail={'encoding': encoding, 'byte_length': blen},
        )

    warnings: List[str] = []
    num_digits = _digits(parsed.get('licence_number_digits') or parsed.get('licence_number'))
    if num_digits.startswith('00'):
        warnings.append('код региона серии в PDF417 начинается с 00')

    issue = _parse_ddmmyyyy(parsed.get('issue_date'))
    expiry = _parse_ddmmyyyy(parsed.get('expiration_date'))
    birth = _parse_ddmmyyyy(parsed.get('birth_date'))

    if issue and expiry:
        if expiry <= issue:
            warnings.append('дата окончания в PDF417 не позже даты выдачи')
        elif not _years_span_matches(issue, expiry, 10):
            warnings.append(
                f'срок действия в PDF417 не равен 10 годам ({parsed.get("issue_date")}..{parsed.get("expiration_date")})'
            )
    if birth and issue and birth >= issue:
        warnings.append('дата рождения в PDF417 не раньше даты выдачи')

    missing_core = [
        k for k in ('last_name', 'first_name', 'birth_date')
        if not parsed.get(k)
    ]
    cats = parsed.get('categories') or []
    if not cats:
        missing_core.append('categories')
    if missing_core:
        warnings.append(f'в PDF417 отсутствуют обязательные поля: {", ".join(missing_core)}')

    unknown_cats = [c for c in cats if str(c).upper() not in _VALID_CATS_UPPER]
    if unknown_cats:
        warnings.append(f'неизвестные категории в PDF417: {", ".join(unknown_cats)}')

    detail = {
        'encoding': encoding,
        'licence_number': parsed.get('licence_number'),
        'categories': list(cats),
        'strategy': barcode.get('strategy'),
    }
    if warnings:
        return _entry(WARN, '; '.join(warnings), detail=detail)
    return _entry(OK, detail=detail)


def _extract_front(
    front: Any,
    explicit_field_checks: Optional[Mapping[str, Any]],
) -> Tuple[Mapping[str, Any], Optional[Mapping[str, Any]]]:
    if front is None:
        return {}, explicit_field_checks
    if isinstance(front, Mapping):
        ocr = front.get('ocr') if isinstance(front.get('ocr'), Mapping) else front
        fc = explicit_field_checks
        if fc is None and isinstance(front.get('field_checks'), Mapping):
            fc = front.get('field_checks')
        return ocr, fc
    ocr = getattr(front, 'ocr', None) or {}
    fc = explicit_field_checks if explicit_field_checks is not None else getattr(front, 'field_checks', None)
    return ocr, fc


def _extract_barcode(back: Any) -> Optional[Mapping[str, Any]]:
    if back is None:
        return None
    if isinstance(back, Mapping):
        if isinstance(back.get('barcode'), Mapping):
            return back['barcode']
        if 'parsed' in back or 'encoding' in back:
            return back
        if 'licence_number_digits' in back:
            return {'format': 'PDF417', 'encoding': 'parsed_dict', 'parsed': back}
        return None
    bc = getattr(back, 'barcode', None)
    return bc if isinstance(bc, Mapping) else None


def cross_check_dl_sides(
    front: Any,
    back: Any,
    *,
    field_checks: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Cross-validate driving licence front OCR against back-side PDF417 barcode.

    ``front`` may be a ``PipelineResults`` or an OCR/viewmodel ``dict``.
    ``back`` may be a ``PipelineResults``, a barcode ``dict``, or a ``parsed`` ``dict``.

    Returns a standard authenticity check dict (``ok`` / ``warn`` / ``suspect`` /
    ``not_applicable``). Any field disagreement is flagged ``suspect`` unless
    every mismatched OCR field was already flagged ``mismatch`` in
    ``field_checks`` (in which case it downgrades to ``warn``).
    """
    ocr, fc = _extract_front(front, field_checks)
    bc = _extract_barcode(back)

    if not bc:
        if not barcode_decoder_available():
            return _entry(NOT_APPLICABLE, 'декодер zxing-cpp не установлен')
        return _entry(NOT_APPLICABLE, 'штрихкод PDF417 на обороте не распознан')

    if bc.get('conflicting_barcodes'):
        return _entry(
            SUSPECT,
            'на обороте ВУ обнаружено несколько конфликтующих штрихкодов PDF417',
            detail={'conflicting_barcodes': True},
        )

    parsed = bc.get('parsed')
    if not isinstance(parsed, Mapping):
        blen = int(bc.get('byte_length') or 0)
        enc = bc.get('encoding')
        if enc == 'binary_unparsed' and _PLAUSIBLE_GIBDD_BINARY_MIN <= blen <= _PLAUSIBLE_GIBDD_BINARY_MAX:
            return _entry(
                NOT_APPLICABLE,
                f'штрихкод PDF417 в бинарном формате ГИБДД ({blen} Б; сверка полей не поддерживается)',
                detail={'encoding': enc, 'byte_length': blen},
            )
        return _entry(
            WARN,
            f'штрихкод PDF417 содержит нестандартную нагрузку ({enc}, {blen} Б)',
            detail={'encoding': enc, 'byte_length': blen},
        )

    matched: List[str] = []
    mismatched: List[Dict[str, Any]] = []
    mismatched_ocr_fields: List[str] = []

    def record(key: str, ocr_field: str, front_val: Any, bc_val: Any, agrees: bool):
        if agrees:
            matched.append(key)
        else:
            mismatched.append({'field': key, 'front': front_val, 'barcode': bc_val})
            mismatched_ocr_fields.append(ocr_field)

    # 1. Licence number (10 digits)
    f_num = _digits(ocr.get('Licence_number'))
    b_num = _digits(parsed.get('licence_number_digits') or parsed.get('licence_number'))
    if len(f_num) == 10 and len(b_num) == 10:
        record('licence_number', 'Licence_number', f_num, b_num, f_num == b_num)

    # 2. Dates (issue, expiration, birth)
    for key, ocr_field in (
        ('issue_date', 'Issue_date'),
        ('expiration_date', 'Expiration_date'),
        ('birth_date', 'Birth_date'),
    ):
        f_raw = ocr.get(ocr_field)
        f_date = canonical_date(ocr_field, f_raw) if isinstance(f_raw, str) and f_raw.strip() else None
        b_date = parsed.get(key)
        if f_date and b_date:
            record(key, ocr_field, f_date, b_date, f_date == b_date)

    # 3. Names (Cyrillic, Ё -> Е)
    for key, ocr_field in (
        ('last_name', 'Last_name_ru'),
        ('first_name', 'First_name_ru'),
        ('middle_name', 'Middle_name_ru'),
    ):
        f_name = _normalize_name(ocr.get(ocr_field))
        b_name = _normalize_name(parsed.get(key))
        if f_name and b_name:
            record(key, ocr_field, f_name, b_name, f_name == b_name)

    # 4. Categories set
    f_cats_raw = ocr.get('Driver_class')
    b_cats_raw = parsed.get('categories')
    if isinstance(f_cats_raw, str) and f_cats_raw.strip() and b_cats_raw:
        f_cats = {c.upper() for c in _parse_categories(f_cats_raw)}
        b_cats = {str(c).translate(_CAT_CYR_TO_LAT).upper() for c in b_cats_raw if str(c).strip()}
        if f_cats and b_cats:
            record('categories', 'Driver_class', sorted(f_cats), sorted(b_cats), f_cats == b_cats)

    # 5. GIBDD 4-digit subdivision code
    f_code = _digits(ocr.get('Issue_organisation_code'))
    b_code = _digits(parsed.get('gibdd_code'))
    if len(f_code) == 4 and len(b_code) == 4:
        record('gibdd_code', 'Issue_organisation_code', f_code, b_code, f_code == b_code)

    total = len(matched) + len(mismatched)
    if total == 0:
        return _entry(NOT_APPLICABLE, 'нет общих полей лицевой стороны и PDF417 для сверки')

    # Guard against empty/stripped personal fields in a forged PDF417 when front OCR has them.
    missing_in_barcode: List[str] = []
    for bc_key, ocr_field in (
        ('last_name', 'Last_name_ru'),
        ('first_name', 'First_name_ru'),
        ('birth_date', 'Birth_date'),
        ('categories', 'Driver_class'),
    ):
        has_front = bool(ocr.get(ocr_field) and str(ocr.get(ocr_field)).strip())
        has_bc = bool(parsed.get(bc_key))
        if has_front and not has_bc:
            missing_in_barcode.append(bc_key)

    score = len(matched) / total
    detail: Dict[str, Any] = {'matched': matched, 'mismatched': mismatched}
    if missing_in_barcode:
        detail['missing_in_barcode'] = missing_in_barcode
    if not mismatched:
        if missing_in_barcode:
            return _entry(
                WARN,
                f'в PDF417 оборота пусты обязательные поля при заполненной лицевой: {", ".join(missing_in_barcode)}',
                score=score,
                detail=detail,
            )
        return _entry(OK, score=score, detail=detail)

    names_str = ', '.join(m['field'] for m in mismatched)
    all_ocr_flagged = all(_field_has_ocr_mismatch(fc, fld) for fld in mismatched_ocr_fields)
    if all_ocr_flagged:
        return _entry(
            WARN,
            f'расхождение лицевой ВУ с PDF417 ({names_str}; возможно, ошибка OCR: field_checks=mismatch)',
            score=score,
            detail=detail,
        )
    return _entry(
        SUSPECT,
        f'расхождение лицевой стороны ВУ с PDF417 оборота: {names_str}',
        score=score,
        detail=detail,
    )


def cross_check_birthcert_qr(
    ocr: Optional[Mapping[str, Any]],
    barcode: Optional[Mapping[str, Any]],
    *,
    field_checks: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """BC-5: cross-validate ``BIRTHCERT_2018`` OCR fields against its QR code."""
    ocr = ocr or {}
    if not barcode:
        if not barcode_decoder_available():
            return _entry(NOT_APPLICABLE, 'декодер zxing-cpp не установлен')
        return _entry(NOT_APPLICABLE, 'QR-код на свидетельстве о рождении не распознан')

    if barcode.get('conflicting_barcodes'):
        return _entry(
            SUSPECT,
            'на свидетельстве обнаружено несколько конфликтующих QR-кодов',
            detail={'conflicting_barcodes': True},
        )

    parsed = barcode.get('parsed')
    if not isinstance(parsed, Mapping):
        return _entry(
            WARN,
            'QR-код свидетельства о рождении не соответствует формату ЕГР ЗАГС',
            detail={'encoding': barcode.get('encoding')},
        )

    matched: List[str] = []
    mismatched: List[Dict[str, Any]] = []
    mismatched_ocr_fields: List[str] = []

    def record(key: str, ocr_field: str, front_val: Any, qr_val: Any, agrees: bool):
        if agrees:
            matched.append(key)
        else:
            mismatched.append({'field': key, 'ocr': front_val, 'qr': qr_val})
            mismatched_ocr_fields.append(ocr_field)

    # 1. Act_number (21 digits)
    f_act = _digits(ocr.get('Act_number'))
    q_act = _digits(parsed.get('act_number'))
    if len(f_act) >= 15 and len(q_act) >= 15:
        record('act_number', 'Act_number', f_act, q_act, f_act == q_act)

    # 2. Act_date
    f_date_raw = ocr.get('Act_date')
    f_date = canonical_date('Act_date', f_date_raw) if isinstance(f_date_raw, str) and f_date_raw.strip() else None
    q_date = parsed.get('act_date')
    if f_date and q_date:
        record('act_date', 'Act_date', f_date, q_date, f_date == q_date)

    # 3. 6-digit blank number inside Licence_number (Roman series has high OCR CER, digits are reliable).
    # Only take trailing 6 digits when QR carries a standard 6-digit number and OCR read stray leading
    # digits (e.g. '1' from Roman 'I'); never truncate a 6-digit OCR number down to a shorter QR number.
    f_lic_digits = _digits(ocr.get('Licence_number'))
    q_num = _digits(parsed.get('number'))
    if len(f_lic_digits) >= 5 and len(q_num) >= 5:
        if len(q_num) == 6 and len(f_lic_digits) > 6:
            tail_ocr = f_lic_digits[-6:]
        else:
            tail_ocr = f_lic_digits
        record('blank_number', 'Licence_number', tail_ocr, q_num, tail_ocr == q_num)

    total = len(matched) + len(mismatched)
    if total == 0:
        return _entry(NOT_APPLICABLE, 'нет общих полей OCR и QR для сверки')

    score = len(matched) / total
    detail = {'matched': matched, 'mismatched': mismatched}
    if not mismatched:
        return _entry(OK, score=score, detail=detail)

    names_str = ', '.join(m['field'] for m in mismatched)
    all_ocr_flagged = all(_field_has_ocr_mismatch(field_checks, fld) for fld in mismatched_ocr_fields)
    if all_ocr_flagged:
        return _entry(
            WARN,
            f'расхождение OCR свидетельства с QR ({names_str}; возможно, ошибка OCR: field_checks=mismatch)',
            score=score,
            detail=detail,
        )
    return _entry(
        SUSPECT,
        f'расхождение полей свидетельства о рождении с QR-кодом: {names_str}',
        score=score,
        detail=detail,
    )


def merge_authenticity_check(
    report: Optional[Dict[str, Any]],
    check_id: str,
    check_entry: Dict[str, Any],
    *,
    doc_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Attach/replace one check in an authenticity report and recompute its aggregate status."""
    out = dict(report) if isinstance(report, Mapping) else {
        'status': 'unavailable',
        'doc_type': doc_type,
        'checks': {},
    }
    checks = dict(out.get('checks') or {})
    checks[check_id] = check_entry
    out['checks'] = checks
    statuses = [c.get('status') for c in checks.values() if isinstance(c, Mapping)]
    if any(s == SUSPECT for s in statuses):
        out['status'] = SUSPECT
    elif any(s == WARN for s in statuses):
        out['status'] = 'review'
    elif any(s == OK for s in statuses):
        out['status'] = 'clean'
    else:
        out['status'] = 'unavailable'
    return out
