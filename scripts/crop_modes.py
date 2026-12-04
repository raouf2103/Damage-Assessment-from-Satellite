"""Crop variants for the building windows (numpy + PIL only, so it can be unit-tested without torch).

crop="clamp"  the current pipeline: 128 px window centred on the building, shifted inward so it stays inside the
              image (identical to src.crops.window_box). Near the image edge the building is off-centre.
crop="centre" the window is always centred on the building; the part outside the image is filled by replicating
              the edge pixels (np.pad mode="edge"), never with black, so the black-crop filter is unaffected.
mark="box"    a 1 px magenta outline of the building's bounding box is drawn on BOTH crops (before and after),
              so the model knows which building carries the label when a window contains several.
Black fractions are measured on the unmarked crop with the same rule as src.crops.black_fraction (max channel <= 5).
"""
import numpy as np

PAD = 64
MARK_COLOR = (255, 0, 255)


def clamp_origin(cx, cy, size, img):
    left = int(round(min(max(cx - size / 2, 0), img - size)))
    top = int(round(min(max(cy - size / 2, 0), img - size)))
    return left, top


def draw_box(a, x0, y0, x1, y1, color=MARK_COLOR):
    """1 px outline of the box (crop coordinates), clipped to the crop; modifies a in place."""
    h, w = a.shape[:2]
    x0, y0 = int(np.floor(x0)), int(np.floor(y0))
    x1, y1 = int(np.ceil(x1)) - 1, int(np.ceil(y1)) - 1
    xa, xb = max(x0, 0), min(x1, w - 1)
    ya, yb = max(y0, 0), min(y1, h - 1)
    if 0 <= x0 < w:
        a[ya:yb + 1, x0] = color
    if 0 <= x1 < w:
        a[ya:yb + 1, x1] = color
    if 0 <= y0 < h:
        a[y0, xa:xb + 1] = color
    if 0 <= y1 < h:
        a[y1, xa:xb + 1] = color


def black_frac(a, thr=5):
    return float((a.max(axis=2) <= thr).mean())


def make_crops(pre_img, post_img, boxes, crop="clamp", mark="none", size=128, img=1024):
    """pre_img/post_img: PIL RGB images; boxes: (n, 4) array of x0, y0, x1, y1.
    Returns A, B (n, size, size, 3) uint8 and the black fractions of the unmarked crops."""
    assert crop in ("clamp", "centre") and mark in ("none", "box")
    pre, post = np.asarray(pre_img), np.asarray(post_img)
    if crop == "centre":
        pw = ((PAD, PAD), (PAD, PAD), (0, 0))
        pre_p, post_p = np.pad(pre, pw, mode="edge"), np.pad(post, pw, mode="edge")
    n = len(boxes)
    A = np.empty((n, size, size, 3), np.uint8)
    B = np.empty_like(A)
    bp, bq = np.empty(n, np.float32), np.empty(n, np.float32)
    for j, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if crop == "clamp":
            left, top = clamp_origin(cx, cy, size, img)
            a, b = pre[top:top + size, left:left + size], post[top:top + size, left:left + size]
        else:
            left, top = int(round(cx - size / 2)), int(round(cy - size / 2))
            pl = min(max(left + PAD, 0), pre_p.shape[1] - size)
            pt = min(max(top + PAD, 0), pre_p.shape[0] - size)
            left, top = pl - PAD, pt - PAD  # window origin in image coordinates (after the safety clip)
            a, b = pre_p[pt:pt + size, pl:pl + size], post_p[pt:pt + size, pl:pl + size]
        bp[j], bq[j] = black_frac(a), black_frac(b)
        A[j], B[j] = a, b
        if mark == "box":
            draw_box(A[j], x0 - left, y0 - top, x1 - left, y1 - top)
            draw_box(B[j], x0 - left, y0 - top, x1 - left, y1 - top)
    return A, B, bp, bq
