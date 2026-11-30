"""Module 2 - Image enhancement (OpenCV): CLAHE, denoise, sharpen, gamma, deskew, perspective."""
import cv2
import numpy as np


def clahe_color(img, clip=2.0, tile=8):
    if img.ndim == 2:
        return cv2.createCLAHE(clip, (tile, tile)).apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clip, (tile, tile)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(img, strength=7):
    if strength <= 0: return img
    big = max(img.shape[:2]) > 1600                   # NLM is slow on huge images
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, strength, 7, 21) if not big else cv2.bilateralFilter(img, 7, 40, 40)
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21) if not big else cv2.bilateralFilter(img, 7, 40, 40)


def sharpen(img, amount=0.6, sigma=1.5):
    if amount <= 0: return img
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def gamma_correct(img, g=1.0):
    if abs(g - 1) < 1e-3: return img
    lut = (np.linspace(0, 1, 256) ** (1 / g) * 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def estimate_skew(img, search=10.0, step=0.5):
    """Angle (deg) that maximises horizontal-projection sharpness of ink (text lines)."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (0, 0), fx=min(1.0, 600 / max(g.shape)), fy=min(1.0, 600 / max(g.shape)))
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    best, ang = -1, 0.0
    h, w = bw.shape
    for a in np.arange(-search, search + 1e-6, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        r = cv2.warpAffine(bw, M, (w, h))
        s = np.var(r.sum(axis=1).astype(np.float64))
        if s > best: best, ang = s, a
    return float(ang)


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def perspective(img, corners_pct):
    """corners_pct: [(x,y)*4] in percent of width/height: TL, TR, BR, BL -> top-down view."""
    h, w = img.shape[:2]
    src = np.float32([(x / 100 * w, y / 100 * h) for x, y in corners_pct])
    W = int(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])))
    H = int(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1])))
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, H))


def enhance_pipeline(img, clip=2.0, denoise_strength=7, sharpen_amt=0.6, gamma=1.0, deskew=False):
    out = img.copy(); info = {}
    if deskew:
        info["skew_deg"] = estimate_skew(out); out = rotate(out, info["skew_deg"])
    out = denoise(out, denoise_strength)
    out = clahe_color(out, clip)
    out = gamma_correct(out, gamma)
    out = sharpen(out, sharpen_amt)
    return out, info
