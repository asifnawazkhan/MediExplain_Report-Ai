"""Phase 1/2: image quality assessment -> decision engine -> adaptive preprocessing.
Same logic and thresholds as the notebook, as one reusable function: preprocess_image(image)."""
import cv2
import numpy as np


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


# ---------- Stage 1: quality assessment ----------
def detect_blur(image):
    score = float(cv2.Laplacian(_gray(image), cv2.CV_64F).var())
    return {"blur_score": round(score, 2), "status": "Blurry" if score < 100 else "Clear"}


def detect_brightness(image):
    score = float(np.mean(_gray(image)))
    status = "Dark" if score < 80 else "Overexposed" if score > 200 else "Normal"
    return {"brightness_score": round(score, 2), "status": status}


def detect_contrast(image):
    score = float(np.std(_gray(image)))
    return {"contrast_score": round(score, 2), "status": "Low Contrast" if score < 40 else "Good Contrast"}


def detect_noise(image):
    gray = _gray(image)
    score = float(np.mean(cv2.absdiff(gray, cv2.medianBlur(gray, 3))))
    status = "High Noise" if score > 10 else "Medium Noise" if score > 5 else "Low Noise"
    return {"noise_score": round(score, 2), "status": status}


def detect_orientation(image):
    edges = cv2.Canny(_gray(image), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)
    angles = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.ravel()
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(angle) <= 45:
                angles.append(angle)
    if not angles:
        return {"angle": 0.0, "status": "Unknown"}
    angle = float(np.median(angles))
    return {"angle": round(angle, 2), "status": "Tilted" if abs(angle) > 1.5 else "Straight"}


def assess_image_quality(image):
    return {"blur": detect_blur(image), "brightness": detect_brightness(image),
            "contrast": detect_contrast(image), "noise": detect_noise(image),
            "orientation": detect_orientation(image)}


# ---------- Stage 2: decision engine ----------
def select_preprocessing(quality):
    techniques = ["grayscale", "resize"]
    if quality["brightness"]["status"] == "Dark":
        techniques.append("brightness_correction")
    if quality["brightness"]["status"] == "Overexposed":
        techniques.append("exposure_correction")
    if quality["contrast"]["status"] == "Low Contrast":
        techniques.append("clahe")
    if quality["noise"]["status"] in ("Medium Noise", "High Noise"):
        techniques.append("denoising")
    if quality["orientation"]["status"] == "Tilted":
        techniques.append("deskewing")
    techniques.append("adaptive_thresholding")
    return techniques


# ---------- Stage 3: adaptive preprocessing ----------
def apply_grayscale(image):
    return _gray(image)


def apply_brightness_correction(image):
    return cv2.convertScaleAbs(image, alpha=1.0, beta=30)


def apply_clahe(image):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)


def apply_denoising(image):
    return cv2.medianBlur(image, 3)


def apply_deskewing(image, angle):
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def apply_adaptive_thresholding(image):
    return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)


def apply_resize(image, target_width=1500):
    height, width = image.shape[:2]
    if width >= target_width:
        return image
    ratio = target_width / width
    return cv2.resize(image, (target_width, int(height * ratio)), interpolation=cv2.INTER_CUBIC)


def apply_preprocessing(image, techniques, quality):
    processed = image.copy()
    if "grayscale" in techniques:
        processed = apply_grayscale(processed)
    if "resize" in techniques:
        processed = apply_resize(processed)
    if "brightness_correction" in techniques:
        processed = apply_brightness_correction(processed)
    if "clahe" in techniques:
        processed = apply_clahe(processed)
    if "denoising" in techniques:
        processed = apply_denoising(processed)
    if "deskewing" in techniques:
        processed = apply_deskewing(processed, quality["orientation"]["angle"])
    if "adaptive_thresholding" in techniques:
        processed = apply_adaptive_thresholding(processed)
    return processed


# ---------- Step 4: one pipeline ----------
def preprocess_image(image):
    quality = assess_image_quality(image)
    techniques = select_preprocessing(quality)
    return {"quality_assessment": quality, "selected_techniques": techniques,
            "processed_image": apply_preprocessing(image, techniques, quality)}
