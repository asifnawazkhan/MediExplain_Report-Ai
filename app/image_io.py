"""Validate an upload (image or PDF) and turn it into OpenCV (BGR) images.
Replaces the Colab cells: files.upload(), extension/format/size/corruption checks, PDF pages."""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config


class InvalidUpload(ValueError):
    """The uploaded file cannot be processed (message is safe to show to the user)."""


def load_images(data: bytes, filename: str) -> list:
    ext = Path(filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise InvalidUpload("Unsupported file type. Please upload a JPG, PNG or PDF.")
    if not data:
        raise InvalidUpload("The uploaded file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidUpload(f"File is too large (maximum {config.MAX_UPLOAD_MB} MB).")
    return _pdf_to_images(data) if ext == ".pdf" else [_decode_image(data)]


def _decode_image(data: bytes):
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()                                   # detects corrupted files
        image = Image.open(io.BytesIO(data))             # verify() closes the file, so reopen
        fmt, (width, height) = image.format, image.size
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise InvalidUpload("The image is corrupted or not a valid JPG/PNG file.")
    if fmt not in ("JPEG", "PNG"):
        raise InvalidUpload("Image content must be JPEG or PNG.")
    if width <= 0 or height <= 0 or width * height > config.MAX_PIXELS:
        raise InvalidUpload("Image dimensions are invalid or too large.")
    array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        raise InvalidUpload("The image could not be read.")
    return array


def _pdf_to_images(data: bytes) -> list:
    import pymupdf
    if not data.startswith(b"%PDF"):
        raise InvalidUpload("The file is not a valid PDF.")
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise InvalidUpload("The PDF could not be opened.")
    try:
        if document.needs_pass:
            raise InvalidUpload("Password-protected PDFs are not supported.")
        if len(document) == 0:
            raise InvalidUpload("The PDF has no pages.")
        if len(document) > config.MAX_PDF_PAGES:
            raise InvalidUpload(f"PDF has too many pages (maximum {config.MAX_PDF_PAGES}).")
        images = []
        for page in document:
            pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return images
    finally:
        document.close()
