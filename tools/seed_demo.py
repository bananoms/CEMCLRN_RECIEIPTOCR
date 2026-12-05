"""Insert SYNTHETIC demo data so you can test training and the dashboard
before collecting real data. Everything is tagged source='synthetic' and is
excluded from training unless you tick "include synthetic". Delete it from the
dashboard (Admin) before training on real data or reporting metrics.

Usage:  python -m tools.seed_demo
"""
import json
import random

from edge import db
from edge.features import rule_label
from edge.config import QUALITY_FEATURE_VERSION

random.seed(7)

# Rough per-class centers for the 13 quality features (see static/quality.js).
CENTERS = {
    "good":       [0.62, 0.22, 0.85, 0.12, 0.30, 0.45, 0.10, 0.55, 0.20, 0.85, 0.45, 0.10, 0.50],
    "blurry":     [0.60, 0.18, 0.45, 0.02, 0.10, 0.42, 0.10, 0.55, 0.20, 0.80, 0.45, 0.10, 0.15],
    "cut_off":    [0.66, 0.20, 0.80, 0.10, 0.27, 0.60, 0.08, 0.55, 0.75, 0.95, 0.85, 0.75, 0.45],
    "no_receipt": [0.40, 0.12, 0.60, 0.04, 0.12, 0.10, 0.30, 0.45, 0.10, 0.10, 0.03, 0.00, 0.20],
}

STORES = ["SARI-SARI ni ALING NENA", "7-ELEVEN TAFT", "MERCURY DRUG", "PUREGOLD JR", "JOLLIBEE VITO CRUZ", "MINISTOP ESPANA"]
ITEMS = ["COKE 1.5L", "LUCKY ME PANCIT", "BEAR BRAND 33G", "SKYFLAKES", "RICE 1KG", "EGG DOZEN", "PAN DE SAL",
         "NESCAFE 3IN1", "SAFEGUARD", "C2 APPLE", "CHICKENJOY 1PC", "PARACETAMOL 500"]


def synthetic_frames(n_per_class=40):
    rows = []
    for label, c in CENTERS.items():
        for _ in range(n_per_class):
            f = [max(0.0, min(1.0, v + random.gauss(0, 0.05))) for v in c]
            rows.append((db.now(), label, None, None, json.dumps(f), QUALITY_FEATURE_VERSION, "synthetic", None))
    db.executemany("INSERT INTO frames (created_at,label,predicted,confidence,features,feature_version,source,model_version)"
                   " VALUES (?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def synthetic_receipt():
    store = random.choice(STORES)
    lines = [(store, "store"), (random.choice(["TIN 123-456-789-000", "VAT REG TIN 009-882-110", "TAFT AVE MANILA"]), "other")]
    d = f"{random.randint(1, 12):02d}/{random.randint(1, 28):02d}/2026 {random.randint(7, 21)}:{random.randint(0, 59):02d}"
    lines.append((d, "date"))
    total = 0.0
    for _ in range(random.randint(2, 6)):
        price = round(random.uniform(10, 250), 2)
        total += price
        lines.append((f"{random.choice(ITEMS)}  {price:.2f}", "item"))
    lines.append((f"SUBTOTAL {total:.2f}", "other"))
    lines.append((f"VAT 12% {total * 0.12 / 1.12:.2f}", "other"))
    lines.append((f"TOTAL {total:.2f}", "total"))
    cash = total + random.choice([0, 20, 50, 100])
    lines.append((f"CASH {cash:.2f}", "payment"))
    lines.append((f"CHANGE {cash - total:.2f}", "payment"))
    lines.append(("THANK YOU COME AGAIN", "other"))
    return lines, round(total, 2)


def synthetic_receipts(n=25):
    for _ in range(n):
        lines, total = synthetic_receipt()
        rid = db.execute("INSERT INTO receipts (created_at,source,ocr_mode,field_model,img_w,img_h,store,total,items)"
                         " VALUES (?,?,?,?,?,?,?,?,?)",
                         (db.now(), "synthetic", "phone", "rules", 1000, 40 * len(lines) + 40, lines[0][0], total, "[]"))
        rows = []
        for i, (text, field) in enumerate(lines):
            y0 = 20 + 40 * i
            pred, conf = rule_label({"text": text}, i, len(lines))
            rows.append((rid, i, text, 40, y0, 40 + 18 * len(text), y0 + 30, 90.0, pred, conf, field, db.now()))
        db.executemany("INSERT INTO lines (receipt_id,idx,text,x0,y0,x1,y1,conf,pred_field,pred_conf,label_field,labeled_at)"
                       " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return n


if __name__ == "__main__":
    f = synthetic_frames()
    r = synthetic_receipts()
    print(f"Inserted {f} synthetic frames and {r} synthetic receipts (source='synthetic').")
    print("Train with 'include synthetic' ticked on the dashboard to test the pipeline.")
