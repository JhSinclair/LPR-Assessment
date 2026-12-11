"""South African licence plate recognition.

Usage:
    python alpr.py <image>     one image, prints a JSON result
    python alpr.py <folder>    every image in a folder, plus a summary table
"""
import sys, json
from datetime import datetime, timezone, timedelta
import cv2
from fast_plate_ocr import LicensePlateRecognizer
from pathlib import Path
from ultralytics import YOLO

timezone = timezone(timedelta(hours=2))
pass_threshold = 0.75          # minimum confidence to accept a plate

# SA plate formats: L = letter, D = digit, then province code
plate_formats = [
    ("Gauteng (old)",  "LLLDDD", "GP"),   # ABC123GP
    ("Gauteng",        "LLDDLL", "GP"),   # AB12CDGP
    ("KwaZulu-Natal",  "LLDDLL", "ZN"),   # BL00MYZN (since Dec 2023)
    ("Eastern Cape",   "LLLDDD", "EC"),   # BCD123EC
]
# max characters before the province code on personalised plates
personalised_max_len = {"GP": 7, "ZN": 7, "EC": 6}

# confidence multiplier per validation result
FORMAT_FACTOR = {
    "exact": 1.0,          # matched as read
    "corrected": 0.9,      # matched after correction
    "personalised": 0.8,   # only loosely checked
}
# letter/digit pairs the OCR confuses
TO_DIGIT = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}
TO_ALPHA = {v: k for k, v in TO_DIGIT.items()}

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "LP-detection.pt"
detector = YOLO(str(MODEL_PATH)) if MODEL_PATH.exists() else None
YOLO_MIN_CONF = 0.15   # minimum detector confidence for a plate box

# plate-specific OCR model
reader = LicensePlateRecognizer("cct-s-v2-global-model")


def result(plate, conf, status, extra=None):
    out = {"plate": plate, "confidence": round(float(conf), 2),
           "timestamp": datetime.now(timezone).isoformat(timespec="seconds"),
           "status": status}
    if extra:
        out.update(extra)
    return out


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("invalid_or_corrupt_image")
    return img


def detect_plate_candidates(img):
    """Find possible plates; YOLO, or contours if the model is missing."""
    if detector is not None:
        return detect_yolo(img)
    return detect_contours(img)


def detect_yolo(img):
    results = detector(img, conf=YOLO_MIN_CONF, verbose=False)[0]
    h_img, w_img = img.shape[:2]
    candidates = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        # pad the box so edge characters are not cut off
        pad_x, pad_y = int(0.05 * (x2 - x1)), int(0.15 * (y2 - y1))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        candidates.append((img[y1:y2, x1:x2], float(box.conf[0])))
    candidates.sort(key=lambda c: c[1], reverse=True)
    return candidates[:5]


def detect_contours(img):
    """Fallback detector: plate-shaped rectangles."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0:
            continue
        aspect = w / h
        if 2.0 < aspect < 6.0 and w > 60:
            candidates.append((img[y:y+h, x:x+w], 0.5))  # fixed confidence
    return candidates[:5]


def preprocess_crop(crop):
    """Crop in RGB plus a contrast-boosted copy for low light."""
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    boosted = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return [rgb, boosted]


def ocr(crop):
    """Read the plate; confidence is the least certain character."""
    pred = reader.run(crop, return_confidence=True)[0]
    text = pred.plate.upper()
    if not text:
        return "", 0.0
    return text, float(min(pred.char_probs[:len(text)]))


def fit_mask(body, mask):
    """Fix letter/digit mix-ups by position, or return None."""
    fixed = ""
    for c, kind in zip(body, mask):
        fixed += TO_ALPHA.get(c, c) if kind == "L" else TO_DIGIT.get(c, c)
    ok = all((c.isalpha() if k == "L" else c.isdigit()) for c, k in zip(fixed, mask))
    return fixed if ok else None


def validate(text):
    """Check text against SA formats; return (plate, kind)."""
    for name, mask, suffix in plate_formats:
        n = len(mask)
        # complete a cut-off province code (FX85THG -> FX85THGP)
        body, tail = text[:n], text[n:]
        if len(tail) == len(suffix) + 1:        # emblem read as a character
            tail = tail[1:]
        tail = "".join(TO_ALPHA.get(c, c) for c in tail)
        if len(body) != n or not tail or not suffix.startswith(tail):
            continue
        fixed = fit_mask(body, mask)
        if fixed:
            plate = fixed + suffix
            return plate, ("exact" if plate == text else "corrected")

    # personalised plate
    for suffix, max_len in personalised_max_len.items():
        if text.endswith(suffix) and 1 <= len(text) - len(suffix) <= max_len:
            return text, "personalised"
    return text, None


def recognise(path):
    try:
        img = load_image(path)
    except ValueError as e:
        return result(None, 0.0, "error", {"reason": str(e)})

    candidates = detect_plate_candidates(img)
    if not candidates:
        return result(None, 0.0, "no_plate_detected")

    # keep the best reading: OCR confidence x format factor
    best = None
    for crop, det_conf in candidates:
        for version in preprocess_crop(crop):
            raw, ocr_conf = ocr(version)
            plate, kind = validate(raw)
            conf = ocr_conf * FORMAT_FACTOR.get(kind, 0.0)
            if best is None or conf > best["conf"] or (best["conf"] == 0 and ocr_conf > best["ocr"]):
                best = {"plate": plate, "raw": raw, "kind": kind, "conf": conf,
                        "ocr": ocr_conf, "det": det_conf}

    details = {"raw_read": best["raw"], "format": best["kind"],
               "ocr_confidence": round(best["ocr"], 2),
               "detector_confidence": round(best["det"], 2)}
    if best["kind"] and best["conf"] >= pass_threshold:
        return result(best["plate"], best["conf"], "success", details)
    return result(None, best["conf"], "low_confidence", details)


def load_expected(folder):
    """Load expected plates from expected.csv, if present."""
    path = Path(folder) / "expected.csv"
    if not path.exists():
        return {}
    import csv
    with open(path, newline="") as f:
        return {row["image"]: row["expected"] for row in csv.DictReader(f)}


def grade(expected, result):
    """Grade a result: Pass, Fail (rejected) or Fail (wrong plate)."""
    if expected is None:
        return "-"
    plate = result["plate"]
    if expected == "NONE":
        return "Pass" if plate is None else "Fail (false plate)"
    if plate == expected:
        return "Pass"
    if plate is None:
        return "Fail (rejected)"
    return "Fail (wrong plate)"


def run_folder(folder):
    images = sorted(p for p in Path(folder).iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    expected = load_expected(folder)
    rows = []
    for img_path in images:
        res = recognise(str(img_path))
        print(img_path.name)
        print(json.dumps(res, indent=2))
        rows.append((img_path.name, expected.get(img_path.name), res))

    # summary table
    print("\nSUMMARY")
    header = f"{'Image':<28}{'Expected':<11}{'Detected':<11}{'Conf':<6}{'Status':<19}Result"
    print(header)
    print("-" * len(header))
    for name, exp, res in rows:
        print(f"{name:<28}{exp or '-':<11}{res['plate'] or 'None':<11}"
              f"{res['confidence']:<6}{res['status']:<19}{grade(exp, res)}")
    graded = [grade(exp, res) for _, exp, res in rows if exp is not None]
    if graded:
        print(f"\nPassed {graded.count('Pass')} of {len(graded)}  |  "
              f"wrong plates returned: {sum('wrong' in g or 'false' in g for g in graded)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python alpr.py <image or folder>")
        sys.exit(1)
    target = Path(sys.argv[1])
    if target.is_dir():
        run_folder(target)
    else:
        print(json.dumps(recognise(str(target)), indent=2))
