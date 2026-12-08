"""Delete all collected quality frames (the Collect tab's data).

    python -m tools.reset_frames            # frames + their thumbnails
    python -m tools.reset_frames --models   # also delete trained quality models

Receipts, line labels and field models are not touched.
Stop the server first.
"""
import argparse
import shutil

from edge import db, registry
from edge.config import MODEL_DIR, THUMB_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", action="store_true", help="also delete all trained quality model versions")
    args = ap.parse_args()

    n = db.one("SELECT COUNT(*) AS n FROM frames")["n"]
    db.execute("DELETE FROM frames")
    thumbs = list(THUMB_DIR.glob("frame_*.jpg")) if THUMB_DIR.exists() else []
    for t in thumbs:
        t.unlink(missing_ok=True)
    print(f"Deleted {n} frames and {len(thumbs)} thumbnails.")

    if args.models:
        reg = registry.get()
        reg["quality"] = {"current": None, "versions": []}
        registry._save(reg)
        shutil.rmtree(MODEL_DIR / "quality", ignore_errors=True)
        print("Deleted all quality model versions. The phone falls back to rules until you retrain.")


if __name__ == "__main__":
    main()
