import cv2, numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_features(path):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = {}
    for i, c in enumerate("BGR"):
        f[f"mean_{c}"] = img[:, :, i].mean(); f[f"std_{c}"] = img[:, :, i].std()
    for i, c in enumerate("HSV"):
        f[f"mean_{c}"] = hsv[:, :, i].mean(); f[f"std_{c}"] = hsv[:, :, i].std()
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    n = h.size
    f["green_ratio"] = ((h > 35) & (h < 85)).sum() / n
    f["yellow_ratio"] = ((h > 20) & (h <= 35)).sum() / n
    f["brown_ratio"] = ((h <= 20) & (v > 30)).sum() / n
    f["dark_ratio"] = (v < 60).sum() / n
    f["edge_density"] = (cv2.Canny(gray, 100, 200) > 0).mean()
    g = graycomatrix(gray, [1], [0], 256, symmetric=True, normed=True)
    for p in ["contrast", "homogeneity", "energy", "correlation"]:
        f[p] = graycoprops(g, p)[0, 0]
    for ch, name in ((h, "H"), (s, "S"), (v, "V")):
        hist, _ = np.histogram(ch, bins=8, range=(0, 256))
        for k, x in enumerate(hist / n):
            f[f"hist_{name}{k}"] = x
    return f