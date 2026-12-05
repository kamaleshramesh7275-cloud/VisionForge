"""Independent OpenCV pixel measurement and Tesseract OCR utilities (Path B2)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

from vtf.config import find_tesseract_cmd


def configure_tesseract() -> str | None:
    """Configure pytesseract command path if Tesseract is installed."""
    cmd = find_tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def tesseract_available() -> bool:
    """Return True if the Tesseract OCR binary can be invoked."""
    return configure_tesseract() is not None


def decode_png(png_bytes: bytes) -> np.ndarray:
    """Decode raw PNG bytes into an OpenCV BGR ndarray."""
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode PNG bytes with OpenCV.")
    return img


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string to OpenCV (B, G, R) tuple."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def color_mask(img_bgr: np.ndarray, hex_color: str, tolerance: int = 18) -> np.ndarray:
    """Return binary mask of pixels matching `hex_color` within BGR L-inf tolerance."""
    target = np.array(hex_to_bgr(hex_color), dtype=np.int16)
    diff = np.abs(img_bgr.astype(np.int16) - target)
    return ((diff[:, :, 0] <= tolerance) & (diff[:, :, 1] <= tolerance) & (diff[:, :, 2] <= tolerance)).astype(
        np.uint8
    ) * 255


def measure_color_contours(
    img_bgr: np.ndarray,
    hex_color: str,
    min_area: int = 40,
    roi: tuple[int, int, int, int] | None = None,
) -> list[dict[str, Any]]:
    """Detect contours of a given color and return bounding boxes, areas, and centroids."""
    mask = color_mask(img_bgr, hex_color)
    if roi is not None:
        x0, y0, x1, y1 = roi
        roi_mask = np.zeros_like(mask)
        roi_mask[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        mask = roi_mask

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results: list[dict[str, Any]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        results.append(
            {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "area": area,
                "cx": x + w / 2.0,
                "cy": y + h / 2.0,
            }
        )
    results.sort(key=lambda item: (item["x"], item["y"]))
    return results


def ocr_extract_tokens(img_bgr: np.ndarray, psm: int = 6) -> tuple[bool, list[str]]:
    """Run Tesseract OCR on BGR image and return (available, non-empty_tokens)."""
    if not configure_tesseract():
        return False, []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Upscale 2x for crisp small-font OCR
    scaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    pil_img = Image.fromarray(scaled)
    raw = pytesseract.image_to_string(pil_img, config=f"--psm {psm}")
    tokens = [tok.strip() for tok in raw.split() if tok.strip()]
    return True, tokens


def ocr_crop_text(img_bgr: np.ndarray, box: tuple[int, int, int, int], psm: int = 7) -> str | None:
    """Run Tesseract OCR on a cropped (x0, y0, x1, y1) box; returns None if unavailable."""
    if not configure_tesseract():
        return None
    x0, y0, x1, y1 = box
    crop = img_bgr[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
    if crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    text = pytesseract.image_to_string(Image.fromarray(scaled), config=f"--psm {psm}")
    return text.strip()
