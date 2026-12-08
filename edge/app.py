"""Edge server (Tier 2): ingests data from the phone, trains and registers
models, serves the current quality model back to the phone, extracts receipt
fields, and hosts the phone web app and the dashboard.

Run:  python -m edge.app            (HTTPS on port 8443)
      python -m edge.app --http     (plain HTTP, for testing on the laptop only)
"""
import argparse
import base64
import io
import json
import time

from flask import Flask, jsonify, request, send_from_directory, abort

from . import db, registry, training, ocr_server
from .config import (FIELD_LABELS, PORT, QUALITY_FEATURE_VERSION, QUALITY_LABELS, QUALITY_N_FEATURES,
                     REVIEW_THRESHOLD, STATIC_DIR, THUMB_DIR)
from .features import build_receipt, is_junk, mask_sensitive

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # photos in server-OCR mode


def _decode_data_url(data_url):
    if not data_url or "," not in data_url:
        return None
    return base64.b64decode(data_url.split(",", 1)[1])


def _save_thumb(prefix, row_id, data_url):
    raw = _decode_data_url(data_url)
    if not raw:
        return None
    name = f"{prefix}_{row_id}.jpg"
    (THUMB_DIR / name).write_bytes(raw)
    return name


def _bad(msg, code=400):
    return jsonify({"error": msg}), code


# --------------------------------------------------------------------- pages

@app.get("/")
def phone_app():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/dashboard")
def dashboard():
    return send_from_directory(STATIC_DIR, "dashboard.html")


@app.get("/static/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_DIR, path)


@app.get("/thumbs/<path:path>")
def thumbs(path):
    return send_from_directory(THUMB_DIR, path)


@app.after_request
def no_cache(resp):
    # Always serve fresh JS/model files so updates reach the phone immediately.
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------- config/models

@app.get("/api/config")
def config():
    return jsonify({
        "quality_labels": QUALITY_LABELS,
        "quality_feature_version": QUALITY_FEATURE_VERSION,
        "quality_n_features": QUALITY_N_FEATURES,
        "field_labels": FIELD_LABELS,
        "review_threshold": REVIEW_THRESHOLD,
        "server_ocr_available": ocr_server.available(),
    })


@app.get("/api/models")
def models():
    return jsonify(registry.get())


@app.get("/api/models/quality/current")
def quality_current():
    model = training.quality_model_json()
    if not model:
        return _bad("No quality model trained yet.", 404)
    return jsonify(model)


@app.post("/api/models/<kind>/<version>/promote")
def promote(kind, version):
    if kind not in registry.KINDS:
        abort(404)
    try:
        registry.promote(kind, version)
    except KeyError:
        return _bad("Unknown version", 404)
    training._field_cache.clear()
    return jsonify({"ok": True, "current": version})


# ---------------------------------------------------------------------- frames

@app.post("/api/frames")
def add_frame():
    b = request.get_json(force=True)
    feats = b.get("features")
    if not isinstance(feats, list) or len(feats) != QUALITY_N_FEATURES:
        return _bad(f"features must be a list of {QUALITY_N_FEATURES} numbers")
    label = b.get("label")
    if label is not None and label not in QUALITY_LABELS:
        return _bad("unknown label")
    fid = db.execute(
        "INSERT INTO frames (created_at,label,predicted,confidence,features,feature_version,source,model_version)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (db.now(), label, b.get("predicted"), b.get("confidence"), json.dumps([float(x) for x in feats]),
         b.get("feature_version", QUALITY_FEATURE_VERSION), b.get("source", "phone"), b.get("model_version")),
    )
    thumb = _save_thumb("frame", fid, b.get("thumb"))
    if thumb:
        db.execute("UPDATE frames SET thumb=? WHERE id=?", (thumb, fid))
    # Larger, correctly proportioned copy for people labeling on the dashboard.
    # The model never uses it; it trains on the 13 features from the small frame.
    _save_thumb("frame", f"{fid}_preview", b.get("preview"))
    return jsonify({"id": fid})


@app.get("/api/frames")
def list_frames():
    unlabeled = request.args.get("unlabeled") == "1"
    limit = min(int(request.args.get("limit", 60)), 500)
    sql = "SELECT * FROM frames"
    if unlabeled:
        sql += " WHERE label IS NULL"
    sql += " ORDER BY id DESC LIMIT ?"
    return jsonify([db.frame_row(r) for r in db.query(sql, (limit,))])


@app.post("/api/frames/<int:fid>/label")
def label_frame(fid):
    label = request.get_json(force=True).get("label")
    if label not in QUALITY_LABELS:
        return _bad("unknown label")
    db.execute("UPDATE frames SET label=? WHERE id=?", (label, fid))
    return jsonify({"ok": True})


@app.delete("/api/frames/<int:fid>")
def delete_frame(fid):
    db.execute("DELETE FROM frames WHERE id=?", (fid,))
    for name in (f"frame_{fid}.jpg", f"frame_{fid}_preview.jpg"):
        (THUMB_DIR / name).unlink(missing_ok=True)
    return jsonify({"ok": True})


# -------------------------------------------------------------------- receipts

@app.post("/api/receipts")
def add_receipt():
    t0 = time.perf_counter()
    payload_bytes = request.content_length or 0
    b = request.get_json(force=True)
    mode = b.get("mode", "phone")
    img_w, img_h = b.get("img_w"), b.get("img_h")

    if mode == "server":
        if not ocr_server.available():
            return _bad("Server OCR is not available. Install Tesseract + pytesseract, or use phone OCR mode.", 503)
        from PIL import Image
        raw = _decode_data_url(b.get("image"))
        if not raw:
            return _bad("image is required in server mode")
        img = Image.open(io.BytesIO(raw))
        img_w, img_h = img.size
        o0 = time.perf_counter()
        lines = ocr_server.ocr_image(img, psm=b.get("psm", 6))
        if b.get("drop_junk", True):
            lines = [l for l in lines if not is_junk(l["text"], l.get("conf"))]
        ocr_ms = (time.perf_counter() - o0) * 1000
    else:
        lines = []
        for l in b.get("lines", []):
            text = (l.get("text") or "").strip()
            if not text:
                continue
            bbox = l.get("bbox") or [None] * 4
            lines.append({"text": text, "x0": bbox[0], "y0": bbox[1], "x1": bbox[2], "y1": bbox[3],
                          "conf": l.get("conf")})
        ocr_ms = (b.get("timings") or {}).get("ocr_ms")

    # Privacy: mask card/account numbers again on the server (the phone masks first).
    for l in lines:
        l["text"] = mask_sensitive(l["text"])

    field_version, preds = training.predict_fields(lines, img_w, img_h)
    for l, (field, conf) in zip(lines, preds):
        l["pred_field"], l["pred_conf"] = field, conf
    summary = build_receipt(lines)
    quality = b.get("quality") or {}
    timings = b.get("timings") or {}

    rid = db.execute(
        """INSERT INTO receipts (created_at,source,ocr_mode,quality_label,quality_conf,quality_model,field_model,
           infer_ms,ocr_ms,server_ms,payload_bytes,image_bytes,img_w,img_h,store,date,total,items)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (db.now(), b.get("source", "phone"), mode, quality.get("label"), quality.get("conf"),
         quality.get("model_version"), field_version, timings.get("infer_ms"), ocr_ms, None,
         payload_bytes, b.get("image_bytes"), img_w, img_h, summary["store"], summary["date"],
         summary["total"], json.dumps(summary["items"])),
    )
    db.executemany(
        "INSERT INTO lines (receipt_id,idx,text,x0,y0,x1,y1,conf,pred_field,pred_conf) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(rid, i, l["text"], l["x0"], l["y0"], l["x1"], l["y1"], l.get("conf"), l["pred_field"], l["pred_conf"])
         for i, l in enumerate(lines)],
    )
    thumb = _save_thumb("receipt", rid, b.get("thumb"))
    server_ms = (time.perf_counter() - t0) * 1000
    db.execute("UPDATE receipts SET thumb=?, server_ms=? WHERE id=?", (thumb, server_ms, rid))
    return jsonify(db.receipt_row(db.one("SELECT * FROM receipts WHERE id=?", (rid,)), with_lines=True))


@app.get("/api/receipts")
def list_receipts():
    limit = min(int(request.args.get("limit", 50)), 500)
    rows = db.query("""SELECT r.*,
            (SELECT COUNT(*) FROM lines l WHERE l.receipt_id=r.id) AS n_lines,
            (SELECT COUNT(*) FROM lines l WHERE l.receipt_id=r.id AND l.label_field IS NOT NULL) AS n_labeled,
            (SELECT COUNT(*) FROM lines l WHERE l.receipt_id=r.id AND l.label_field IS NULL AND l.pred_conf < ?) AS n_uncertain
            FROM receipts r ORDER BY r.id DESC LIMIT ?""", (REVIEW_THRESHOLD, limit))
    return jsonify([db.receipt_row(r) for r in rows])


@app.get("/api/receipts/<int:rid>")
def get_receipt(rid):
    r = db.one("SELECT * FROM receipts WHERE id=?", (rid,))
    if not r:
        abort(404)
    return jsonify(db.receipt_row(r, with_lines=True))


@app.post("/api/receipts/<int:rid>/labels")
def label_receipt(rid):
    """Body: {"labels": {"<line_id>": "<field>", ...}}. Saves human labels and
    rebuilds the receipt summary from them."""
    labels = request.get_json(force=True).get("labels", {})
    ts = db.now()
    for line_id, field in labels.items():
        if field not in FIELD_LABELS:
            return _bad(f"unknown field {field}")
        db.execute("UPDATE lines SET label_field=?, labeled_at=? WHERE id=? AND receipt_id=?",
                   (field, ts, int(line_id), rid))
    lines = db.query("SELECT * FROM lines WHERE receipt_id=? ORDER BY idx", (rid,))
    s = build_receipt(lines)
    db.execute("UPDATE receipts SET store=?, date=?, total=?, items=? WHERE id=?",
               (s["store"], s["date"], s["total"], json.dumps(s["items"]), rid))
    return jsonify(db.receipt_row(db.one("SELECT * FROM receipts WHERE id=?", (rid,)), with_lines=True))


@app.delete("/api/receipts/<int:rid>")
def delete_receipt(rid):
    db.execute("DELETE FROM lines WHERE receipt_id=?", (rid,))
    db.execute("DELETE FROM receipts WHERE id=?", (rid,))
    return jsonify({"ok": True})


# -------------------------------------------------------------------- training

@app.post("/api/train/<kind>")
def train(kind):
    include_synth = bool((request.get_json(silent=True) or {}).get("include_synthetic"))
    try:
        if kind == "quality":
            result = training.train_quality(include_synthetic=include_synth)
        elif kind == "fields":
            result = training.train_fields(include_synthetic=include_synth)
        else:
            abort(404)
    except training.TrainingError as e:
        return _bad(str(e))
    return jsonify(result)


# ------------------------------------------------------------------ monitoring

@app.get("/api/stats")
def stats():
    def scalar(sql, params=()):
        r = db.one(sql, params)
        return list(r.values())[0] if r else None

    frame_counts = {r["label"] or "unlabeled": r["n"] for r in
                    db.query("SELECT label, COUNT(*) AS n FROM frames WHERE source!='synthetic' GROUP BY label")}
    pred_dist = {r["predicted"] or "none": r["n"] for r in
                 db.query("SELECT predicted, COUNT(*) AS n FROM frames WHERE source!='synthetic' "
                          "AND created_at >= datetime('now','-1 day') GROUP BY predicted")}
    field_counts = {r["label_field"]: r["n"] for r in
                    db.query("SELECT label_field, COUNT(*) AS n FROM lines WHERE label_field IS NOT NULL GROUP BY label_field")}
    corr = db.one("""SELECT COUNT(*) AS labeled, SUM(CASE WHEN label_field != pred_field THEN 1 ELSE 0 END) AS corrected
                     FROM lines WHERE label_field IS NOT NULL""")
    lat = db.one("""SELECT AVG(infer_ms) AS infer_ms, AVG(ocr_ms) AS ocr_ms, AVG(server_ms) AS server_ms,
                    AVG(payload_bytes) AS payload_bytes, AVG(image_bytes) AS image_bytes,
                    AVG(quality_conf) AS quality_conf FROM receipts WHERE source!='synthetic'""")
    return jsonify({
        "frames": frame_counts,
        "frames_synthetic": scalar("SELECT COUNT(*) FROM frames WHERE source='synthetic'"),
        "predictions_last_24h": pred_dist,
        "receipts": scalar("SELECT COUNT(*) FROM receipts WHERE source!='synthetic'"),
        "receipts_synthetic": scalar("SELECT COUNT(*) FROM receipts WHERE source='synthetic'"),
        "lines_labeled": field_counts,
        "field_correction_rate": (corr["corrected"] or 0) / corr["labeled"] if corr["labeled"] else None,
        "latency": lat,
        "current_models": {k: registry.current(k) for k in registry.KINDS},
    })


@app.post("/api/admin/clear_synthetic")
def clear_synthetic():
    db.execute("DELETE FROM lines WHERE receipt_id IN (SELECT id FROM receipts WHERE source='synthetic')")
    db.execute("DELETE FROM receipts WHERE source='synthetic'")
    db.execute("DELETE FROM frames WHERE source='synthetic'")
    return jsonify({"ok": True})


# ------------------------------------------------------------------------- run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="plain HTTP (camera only works on the laptop itself)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    from .gen_cert import CERT_PATH, KEY_PATH, generate, local_ips
    ssl_context = None
    scheme = "http"
    if not args.http:
        if not (CERT_PATH.exists() and KEY_PATH.exists()):
            generate()
        ssl_context = (str(CERT_PATH), str(KEY_PATH))
        scheme = "https"

    print("\n=== Receipt Digitizer edge server ===")
    print(f"Server OCR available: {ocr_server.available()}")
    print("Open on the PHONE (same Wi-Fi or hotspot):")
    for ip in local_ips():
        if ip != "127.0.0.1":
            print(f"   {scheme}://{ip}:{args.port}/")
    print(f"Dashboard on the laptop: {scheme}://localhost:{args.port}/dashboard\n")
    app.run(host="0.0.0.0", port=args.port, ssl_context=ssl_context, threaded=True, debug=False)


if __name__ == "__main__":
    main()
