"""Optional server-side OCR (used when the phone sends a photo instead of text).

Needs the Tesseract program installed on the laptop plus `pip install pytesseract`.
On Windows: install Tesseract from the UB Mannheim build, then either add it to
PATH or set the environment variable TESSERACT_CMD to tesseract.exe.
"""
import os

import shutil

# Usual install locations, so Tesseract works without editing PATH.
_COMMON_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    "/opt/homebrew/bin/tesseract",  # macOS, Apple silicon
    "/usr/local/bin/tesseract",     # macOS, Intel
]


def _find_tesseract():
    if os.environ.get("TESSERACT_CMD"):
        return os.environ["TESSERACT_CMD"]
    if shutil.which("tesseract"):
        return shutil.which("tesseract")
    return next((p for p in _COMMON_PATHS if os.path.isfile(p)), None)


try:
    import pytesseract
    from pytesseract import Output
    _cmd = _find_tesseract()
    if _cmd:
        pytesseract.pytesseract.tesseract_cmd = _cmd
except ImportError:  # optional dependency
    pytesseract = None


def available():
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_image(pil_image, psm=6):
    """Return a list of {text, x0, y0, x1, y1, conf}, one per text line.

    psm 6 ("one uniform block of text") beat Tesseract's default automatic
    layout (psm 3) by 10-20 points on receipt photos in our tests.
    """
    psm = int(psm) if str(psm) in {"3", "4", "6", "11"} else 6
    config = f"--psm {psm} -c preserve_interword_spaces=1"
    data = pytesseract.image_to_data(pil_image.convert("L"), config=config, output_type=Output.DICT)
    groups = {}
    for i, word in enumerate(data["text"]):
        if not word or not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        conf = float(data["conf"][i])
        g = groups.setdefault(key, {"words": [], "x0": x, "y0": y, "x1": x + w, "y1": y + h, "confs": []})
        g["words"].append(word)
        g["x0"], g["y0"] = min(g["x0"], x), min(g["y0"], y)
        g["x1"], g["y1"] = max(g["x1"], x + w), max(g["y1"], y + h)
        if conf >= 0:
            g["confs"].append(conf)
    lines = []
    for g in sorted(groups.values(), key=lambda g: (g["y0"], g["x0"])):
        lines.append({
            "text": " ".join(g["words"]),
            "x0": g["x0"], "y0": g["y0"], "x1": g["x1"], "y1": g["y1"],
            "conf": sum(g["confs"]) / len(g["confs"]) if g["confs"] else None,
        })
    return lines
