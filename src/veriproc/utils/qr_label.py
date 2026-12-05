"""Read a part's reel / bag label (QR, DataMatrix or a 1D barcode) and reduce it to the code we compare.

A supplier label carries more than the part: lot, quantity, date, order number. Those
change with every new reel, so comparing the whole text would fail on the next reel of
the SAME part. `label_key()` keeps only what names the part:

  * ECIA / ANSI MH10.8.2 labels (Digi-Key, Mouser, Farnell, most reels):
        [)> RS 06 GS P<cust pn> GS 1P<manufacturer pn> GS 1T<lot> GS Q<qty> RS EOT
    -> the `1P` field (manufacturer part number); `P` if there is no `1P`
  * LCSC labels:  {pbn:..,on:..,pc:C8734,pm:STM32F103C8T6,qty:100,..}
    -> `pm` (manufacturer part); `pc` if there is no `pm`
  * anything else (our own sticker, a plain part number) -> the whole text, trimmed

Decoding is local (zxing-cpp, OpenCV as a fallback): no model, no network, ~25 ms a frame.
2D codes (QR, Micro QR, DataMatrix) carry the whole label; 1D barcodes (Code 128, Code 39,
Code 93, EAN / UPC, ITF, Codabar) are read too, for stickers that have only a barcode. When a
2D code is in view, the 1D barcodes beside it are left out: a supplier label prints its lot
and quantity as extra barcodes, and the 2D code already holds the part.

zxing reads a 1D barcode only while it is within ~15-20 degrees of level (or of upright). When
it finds nothing, OpenCV's barcode detector looks once more (~15 ms): it finds an EAN / UPC
barcode at any angle, so a retail barcode held tilted 30-60 degrees still reads. (OpenCV reads
only EAN / UPC: a Code 128 has to be held roughly level or upright.)
"""

from __future__ import annotations

import re
import threading

import numpy as np

try:
    import zxingcpp  # Libs/qr_lib on the Pi
    _HAVE_ZXING = True
except Exception:  # pragma: no cover - depends on the machine
    zxingcpp = None
    _HAVE_ZXING = False

GS, RS, EOT = "\x1d", "\x1e", "\x04"
# zxing's default text mode shows the separators as control pictures; some scanners write <GS>.
_SEPARATORS = {
    "␝": GS, "␞": RS, "␄": EOT,
    "<GS>": GS, "<RS>": RS, "<EOT>": EOT, "{GS}": GS, "{RS}": RS,
}
# Data identifiers we care about, longest first so "1P" is not read as "P" + "1...".
_ECIA_IDS = ("1P", "P", "1T", "1K", "K", "10D", "9D", "Q", "4L")
_LCSC_FIELD = re.compile(r"([A-Za-z]+)\s*:\s*([^,{}]*)")


def normalize(text: str) -> str:
    for old, new in _SEPARATORS.items():
        text = text.replace(old, new)
    return text


def parse_fields(text: str) -> dict[str, str]:
    """Named fields of a supplier label ({} for a plain code)."""
    text = normalize(text or "").strip()
    if text.startswith("{") and ":" in text:                       # LCSC
        return {k.lower(): v.strip() for k, v in _LCSC_FIELD.findall(text)}
    if text.startswith("[)>") or GS in text:                       # ECIA / MH10.8.2
        fields: dict[str, str] = {}
        for part in re.split(f"[{GS}{RS}{EOT}\r\n]", text):
            part = part.strip()
            for ident in _ECIA_IDS:
                if part.startswith(ident) and len(part) > len(ident):
                    fields.setdefault(ident, part[len(ident):].strip())
                    break
        return fields
    return {}


def label_key(text: str) -> str:
    """The part of the label that names the part (see the module docstring). "" if empty."""
    fields = parse_fields(text)
    for name in ("1P", "pm", "P", "pc"):
        if fields.get(name):
            return fields[name].strip().upper()
    plain = normalize(text or "")
    plain = "".join(ch for ch in plain if ch.isprintable()).strip()
    return plain.upper()


def same_part(a: str, b: str) -> bool:
    return bool(a) and bool(b) and a.strip().upper() == b.strip().upper()


MATRIX_FORMATS = ("QRCode", "MicroQRCode", "DataMatrix")
LINEAR_FORMATS = ("Code128", "Code39", "Code93", "EAN13", "EAN8", "UPCA", "UPCE", "ITF", "Codabar")


def _formats(names) -> list:
    return [getattr(zxingcpp.BarcodeFormat, n) for n in names if hasattr(zxingcpp.BarcodeFormat, n)]


class LabelReader:
    """Every QR / DataMatrix / barcode text in a grey (fastest) or BGR frame."""

    def __init__(self, backend: str = "auto"):
        choice = backend.lower()
        if choice == "auto":
            choice = "zxing" if _HAVE_ZXING else "opencv"
        if choice == "zxing" and not _HAVE_ZXING:
            raise RuntimeError("zxing backend asked for but zxingcpp is not importable")
        self.backend = choice
        self._cv = None
        self._own = threading.local()        # OpenCV's any-angle reader: one per thread (read() is
                                              # called from several threads at once on the VMS)
        if choice == "zxing":
            self._matrix = set(_formats(MATRIX_FORMATS))
            self._formats = _formats(MATRIX_FORMATS + LINEAR_FORMATS)
        if choice == "opencv":
            import cv2
            self._cv = cv2.QRCodeDetector()      # QR only: DataMatrix needs zxing

    def read(self, frame: np.ndarray) -> list[str]:
        if frame is None or getattr(frame, "size", 0) == 0:
            return []
        if self.backend == "zxing":
            found = zxingcpp.read_barcodes(frame, formats=self._formats,
                                           text_mode=zxingcpp.TextMode.Plain)
            found = [r for r in found if r.text]
            matrix = [r for r in found if r.format in self._matrix]
            texts = [r.text for r in (matrix or found)]          # a 2D code wins (module docstring)
        else:
            text, _, _ = self._cv.detectAndDecode(frame)
            texts = [text] if text else []
        if not texts:
            texts = self._tilted_barcodes(frame)
        seen, out = set(), []
        for t in texts:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def _tilted_barcodes(self, frame: np.ndarray) -> list[str]:
        """1D barcodes at any angle (OpenCV), for when zxing found nothing. [] without OpenCV."""
        detector = getattr(self._own, "barcode", False)
        if detector is False:
            try:
                import cv2
                detector = cv2.barcode.BarcodeDetector()
            except Exception:
                detector = None
            self._own.barcode = detector
        if detector is None:
            return []
        try:
            ok, texts, _types, _points = detector.detectAndDecodeMulti(frame)
        except Exception:
            return []
        return [t for t in (texts or ()) if t] if ok else []
