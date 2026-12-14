"""Simple lesion region preview for dermoscopic images (display only)."""

import cv2
import numpy as np
from PIL import Image


def lesion_preview(image: Image.Image) -> Image.Image:
    """Remove hairs and paint the surrounding skin white."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]

    # 1. Hair removal
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    hairs = (lines > 12).astype(np.uint8) * 255
    clean = cv2.inpaint(rgb, hairs, 3, cv2.INPAINT_TELEA)

    # 2. Find areas that are darker and browner than skin, away from the edges
    lab = cv2.cvtColor(clean, cv2.COLOR_RGB2LAB).astype(np.float32)
    brown = lab[..., 2] - 0.6 * lab[..., 0]
    brown = cv2.normalize(brown, None, 0, 255,
                          cv2.NORM_MINMAX).astype(np.uint8)
    light = 255 - cv2.GaussianBlur(brown, (7, 7), 0)
    inside = np.zeros((h, w), np.uint8)
    cv2.ellipse(inside, (w // 2, h // 2),
                (int(w * 0.38), int(h * 0.40)), 0, 0, 360, 255, -1)
    level, _ = cv2.threshold(light[inside > 0].reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((light <= level) & (inside > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    # 3. Join nearby patches and pick the large region nearest the centre
    size = w // 25 | 1
    joined = cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (size, size)))
    contours, _ = cv2.findContours(
        joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def rank(c):
        x, y, cw, ch = cv2.boundingRect(c)
        dist = np.hypot((x + cw / 2) / w - 0.5, (y + ch / 2) / h - 0.5)
        return cv2.contourArea(c) * max(0.05, 1 - 2.5 * dist)

    if not contours:
        return Image.fromarray(clean)
    largest = max(contours, key=rank)
    if cv2.contourArea(largest) < 0.01 * h * w:
        return Image.fromarray(clean)

    # 4. Keep everything inside a smooth outline around those patches
    region = np.zeros((h, w), np.uint8)
    cv2.drawContours(region, [largest], -1, 255, -1)
    points = cv2.findNonZero(cv2.bitwise_and(mask, region))
    final = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(final, cv2.convexHull(points), 255)
    margin = w // 30 | 1
    final = cv2.dilate(final, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (margin, margin)))
    return Image.fromarray(np.where(final[..., None] > 0, clean, 255).astype(np.uint8))
