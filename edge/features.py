"""Text-line features, rule-based pre-labels, parsing and privacy masking.

Each OCR line becomes one example for the field classifier:
text  -> character n-gram TF-IDF (handled in training.py)
other -> the numeric features below (position on the receipt + regex cues)
"""
import math
import re

AMOUNT_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)[.,](\d{2})(?!\d)")
DATE_RE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4})\b",
    re.I,
)
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(:\d{2})?\s*(am|pm)?\b", re.I)
TOTAL_RE = re.compile(r"\b(grand\s*total|total|amount\s*due|total\s*due|net\s*amount|amt\s*due)\b", re.I)
SUBTOTAL_RE = re.compile(r"\b(sub\s*-?\s*total|subtotal)\b", re.I)
TAX_RE = re.compile(r"\b(vat|tax|vatable|vat-?exempt|zero[- ]rated|service\s*charge)\b", re.I)
PAYMENT_RE = re.compile(r"\b(cash|change|card|visa|master\s*card|mastercard|gcash|maya|paymaya|tendered|credit|debit|paid)\b", re.I)
CURRENCY_RE = re.compile(r"(₱|php|\bp\s?\d)", re.I)
QTY_RE = re.compile(r"^\s*\d+\s*(x|@|pc|pcs)?\s", re.I)
# 12-19 digits possibly separated by spaces or dashes = probable card/account number
CARD_RE = re.compile(r"\b(?:\d[ -]?){12,19}\b")

NUMERIC_FEATURE_NAMES = [
    "y_center", "x_center", "width", "height", "rel_index", "first_two", "last_three",
    "log_len", "digit_ratio", "alpha_ratio", "upper_ratio", "n_numbers",
    "has_amount", "ends_with_amount", "has_total_kw", "has_subtotal_kw", "has_tax_kw",
    "has_payment_kw", "has_date", "has_time", "starts_with_qty", "has_currency",
]


JUNK_MIN_CONF = 30  # Tesseract line confidence (0-100) below which a line is treated as noise


def is_junk(text, conf=None, min_conf=JUNK_MIN_CONF):
    """True for OCR noise: background texture, logos, edges of other papers.

    Kept: anything with a price or date, or with a real word/number (3+ letters
    or digits) that makes up at least half of the visible characters.
    Must match isJunkLine() in static/app.js.
    """
    text = (text or "").strip()
    if conf is not None and conf < min_conf:
        return True
    if AMOUNT_RE.search(text) or DATE_RE.search(text):
        return False
    tokens = re.findall(r"[A-Za-z0-9]+", text)
    alnum = sum(len(t) for t in tokens)
    visible = len(re.sub(r"\s", "", text).replace("*", ""))
    if alnum < 3 or max((len(t) for t in tokens), default=0) < 3:
        return True
    return alnum / max(visible, 1) < 0.5


def mask_sensitive(text):
    """Keep only the last 4 digits of anything that looks like a card/account number."""
    def repl(m):
        digits = re.sub(r"\D", "", m.group(0))
        return "**** " + digits[-4:]
    return CARD_RE.sub(repl, text)


def parse_amount(text):
    """Return the last money-looking number in the line, or None."""
    matches = AMOUNT_RE.findall(text)
    if not matches:
        return None
    whole, cents = matches[-1]
    try:
        return float(whole.replace(",", "") + "." + cents)
    except ValueError:
        return None


def parse_date(text):
    m = DATE_RE.search(text)
    return m.group(0) if m else None


def line_numeric_features(line, idx, n_lines, img_w, img_h):
    text = line.get("text", "") or ""
    x0, y0, x1, y1 = (line.get(k) for k in ("x0", "y0", "x1", "y1"))
    w = max(float(img_w or 1), 1.0)
    h = max(float(img_h or 1), 1.0)
    if None in (x0, y0, x1, y1):
        xc, yc, bw, bh = 0.5, (idx + 0.5) / max(n_lines, 1), 0.5, 0.02
    else:
        xc, yc = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        bw, bh = (x1 - x0) / w, (y1 - y0) / h
    n_chars = max(len(text), 1)
    letters = [c for c in text if c.isalpha()]
    stripped = text.strip()
    return [
        yc, xc, bw, bh,
        idx / max(n_lines - 1, 1),
        1.0 if idx < 2 else 0.0,
        1.0 if idx >= n_lines - 3 else 0.0,
        math.log1p(len(text)),
        sum(c.isdigit() for c in text) / n_chars,
        len(letters) / n_chars,
        (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        float(len(re.findall(r"\d+(?:[.,]\d+)?", text))),
        1.0 if AMOUNT_RE.search(text) else 0.0,
        1.0 if re.search(r"\d[.,]\d{2}\s*$", stripped) else 0.0,
        1.0 if TOTAL_RE.search(text) and not SUBTOTAL_RE.search(text) else 0.0,
        1.0 if SUBTOTAL_RE.search(text) else 0.0,
        1.0 if TAX_RE.search(text) else 0.0,
        1.0 if PAYMENT_RE.search(text) else 0.0,
        1.0 if DATE_RE.search(text) else 0.0,
        1.0 if TIME_RE.search(text) else 0.0,
        1.0 if QTY_RE.search(text) else 0.0,
        1.0 if CURRENCY_RE.search(text) else 0.0,
    ]


def rule_label(line, idx, n_lines):
    """Hand-written rules. Used before any field model is trained, and as
    pre-annotation so labeling goes faster (humans only correct mistakes)."""
    text = line.get("text", "") or ""
    letters = sum(c.isalpha() for c in text)
    if TOTAL_RE.search(text) and not SUBTOTAL_RE.search(text) and AMOUNT_RE.search(text):
        return "total", 0.55
    if PAYMENT_RE.search(text):
        return "payment", 0.5
    if DATE_RE.search(text):
        return "date", 0.55
    if idx < 2 and letters >= 3 and not AMOUNT_RE.search(text):
        return "store", 0.45
    if AMOUNT_RE.search(text) and letters >= 2 and not (SUBTOTAL_RE.search(text) or TAX_RE.search(text)):
        return "item", 0.45
    return "other", 0.4


def build_receipt(lines):
    """Turn per-line field predictions/labels into a structured receipt."""
    def field(l):
        return l.get("label_field") or l.get("pred_field")

    store = next((l["text"].strip() for l in lines if field(l) == "store"), None)
    date = None
    for l in lines:
        if field(l) == "date":
            date = parse_date(l["text"]) or l["text"].strip()
            break
    totals = [parse_amount(l["text"]) for l in lines if field(l) == "total"]
    totals = [t for t in totals if t is not None]
    total = max(totals) if totals else None
    items = []
    for l in lines:
        if field(l) == "item":
            amount = parse_amount(l["text"])
            name = AMOUNT_RE.sub("", l["text"]).strip(" .:-*₱")
            items.append({"name": name or l["text"].strip(), "amount": amount})
    return {"store": store, "date": date, "total": total, "items": items}
