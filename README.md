# Receipt Digitizer: a Mobile + Edge ML system

A phone camera checks receipt photo quality with an on-device model, reads the
text on the phone, masks card numbers, and sends **only text** to a local edge
server. The edge server extracts the store, date, items and total, collects
labels, **trains both models**, keeps a **model registry**, and pushes the
current quality model back to the phone.

| Tier               | Runs on                   | Does                                                                                                                                                                                                                                                             |
| ------------------ | ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tier 1: Mobile** | Phone browser (`static/`) | Quality model (13 image features → MLP, ~300 parameters) on every camera frame; auto-capture; OCR with Tesseract.js; card-number masking; data and label collection                                                                                              |
| **Tier 2: Edge**   | Windows laptop (`edge/`)  | Ingests frames, labels and OCR lines (SQLite); trains the quality MLP and the field classifier (char n-gram TF-IDF + 22 numeric features → logistic regression); evaluates on held-out data; versioned model registry; serves the phone app, model and dashboard |

```
PHONE (Mobile)                                   LAPTOP (Edge)
camera -> 13 features -> quality MLP --+         Flask server (HTTPS, port 8443)
          (good/blurry/cut_off/none)   |          - /api/frames    quality training data
auto-capture -> Tesseract.js OCR       |          - /api/receipts  OCR lines -> field model
          -> mask card numbers         +--------> - /api/train/*   train + evaluate + register
          -> POST text lines (~1 KB)  <---------- - current quality model (JSON)
uncertain frames -> laptop for labels             - dashboard: stats, labeling, registry
```

## Run it on Windows

### 1. Install Python (once)

Install **Python 3.11 or 3.12** from python.org. Tick **"Add python.exe to PATH"** in the installer.

### 2. Set up the project (once)

Unzip the folder (or `git clone` your repo), then double-click **`setup.bat`**.
It creates a virtual environment (`.venv`), installs the packages and makes an HTTPS certificate.

Manual equivalent in PowerShell:

```powershell
cd receipt-digitizer
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m edge.gen_cert
```

For macOS:

```
cd receipt-digitizer
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
python3 -m edge.gen_cert
```

On macOS, start the server with `./run.sh` (run `chmod +x run.sh` once). When macOS asks whether Python may accept incoming connections, click **Allow**.

### 3. Put the phone and laptop on the same network

Use the **phone's hotspot** (connect the laptop to it) or a home Wi-Fi.
Campus Wi-Fi often blocks devices from reaching each other, so use a hotspot for the demo.

### 4. Allow the port through Windows Firewall (once)

Right-click **`allow_firewall.bat`** → **Run as administrator**.
If Windows shows a firewall prompt when the server starts, tick **Private** (and **Public** if you're on a hotspot) and allow.

### 5. Start the server

Double-click **`run.bat`** (or `python -m edge.app`; on macOS `./run.sh`). It prints something like:

```
Open on the PHONE (same Wi-Fi or hotspot):
   https://192.168.43.120:8443/
Dashboard on the laptop: https://localhost:8443/dashboard
```

### 6. Open the phone app

On the phone, open the printed `https://<laptop-ip>:8443/` address in **Chrome (Android)** or **Safari (iPhone)**.
You'll see a certificate warning (the certificate is self-signed): tap **Advanced → Proceed**. Allow camera access.

Open **https://localhost:8443/dashboard** on the laptop (accept the same warning).

If the laptop's IP changes (new hotspot), the warning just appears again. Run `python -m edge.gen_cert` to refresh the certificate if you like.

## Using it

### First: check the pipeline with synthetic data (optional, 2 minutes)

```powershell
python -m tools.seed_demo
```

On the dashboard, tick **include synthetic demo data** and train both models. You'll see metrics, confusion matrices and registry versions.
**Then delete it** (Dashboard → Admin → Delete synthetic demo data) before collecting real data. Never report synthetic metrics.

### Collect real data and train

1. **Quality frames (phone → Collect tab).** Pick a label and press **Save 1** or **Burst ×10**:
   - `good`: whole receipt in frame, sharp, decent light
   - `blurry`: moving phone / out of focus
   - `cut_off`: part of the receipt outside the frame
   - `no_receipt`: table, hands, background

   Aim for **50+ per class** across different receipts, lighting and backgrounds.

2. **Train the quality model** (dashboard or phone Settings). The phone downloads the new version within 30 s (see the `quality: vN` tag).
3. **Scan receipts (Scan tab).** Auto-capture triggers on confident `good` frames, or press **Capture now**. The first OCR run downloads Tesseract.js (needs internet once).
4. **Label lines.** After each scan, correct each line's field (store / date / item / total / payment / other) and press **Save labels**. Orange lines are ones the model is unsure about.
5. **Train the field model** after about **20+ labeled receipts**. It's evaluated on **held-out receipts** (split by receipt, so lines from one receipt never appear in both train and test).
6. **Active learning:** when the phone's model is unsure, it sends that frame to the dashboard's **Frames to label** panel. Label them and retrain.
7. **Registry:** each training run becomes a new version with its metrics. A new version is promoted automatically only if its macro F1 is at least the current one's; you can promote any version manually.

### OCR modes

- **Phone (default):** Tesseract.js in the browser; only text is sent (about 1 KB vs about 300 KB for a photo). Needs internet the first time to download the OCR engine and English data (about 10 MB), cached afterwards.
- **Laptop:** the phone sends the photo and the server runs Tesseract. Install Tesseract for Windows (UB Mannheim build) and `pip install pytesseract`. If `tesseract.exe` isn't on PATH, set `TESSERACT_CMD` to its full path before running. On macOS: `brew install tesseract`.

### Getting better OCR results

The phone settings below apply to both OCR modes:

- **OCR page layout: Single block of text (psm 6).** The default. In our tests it read receipts 10–20 points more accurately than Tesseract's automatic layout (psm 3), which often splits item names from their prices.
- **Crop to the receipt and boost contrast.** Crops to the paper found by the quality step and stretches contrast between the 2nd and 98th brightness percentiles, so one shadow or glare spot doesn't cancel the effect. Upscaling and black-and-white thresholding made results worse in our tests, so they aren't used.
- **Use full-resolution photo.** Takes a real photo instead of a video frame where the browser supports it (Chrome on Android); otherwise it uses the video frame.
- After each scan, open **OCR input** under the result to see exactly what Tesseract read, plus its average confidence.

Scanning tips: lay the receipt flat on a dark surface, fill most of the frame, avoid shadows and glare, and hold still.

## How this meets the project specification

| Requirement                                  | Where                                                                                       |
| -------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Two environments                             | Mobile (phone browser) + Edge (local laptop server)                                         |
| Tier 1 runs a lightweight model in real time | `static/quality.js`: 13-feature MLP every 250 ms; also on-device OCR                        |
| Tier 1 collects data                         | Collect tab, uncertain-frame uploads, OCR lines from every scan                             |
| Tier 2 ingests Tier 1 data                   | `POST /api/frames`, `POST /api/receipts` → SQLite (`data/app.db`)                           |
| Tier 2 trains a more complex model           | `edge/training.py`: field classifier (~2,000+ features) and the phone's quality model       |
| Tier 2 stores and manages models             | `edge/registry.py`: `data/models/<kind>/<version>/`, `registry.json`, auto/manual promotion |
| Git, `.gitignore`                            | Data, models, certs and the database are gitignored; code and configs are tracked           |

## Metrics to report (from the dashboard)

- Quality model: accuracy, macro F1, per-class precision/recall, confusion matrix, parameters and size (KB), on-phone inference time (ms/frame)
- Field model: accuracy, macro F1, **total-field recall**, evaluated on held-out receipts
- System: data sent per receipt vs photo size, OCR time, edge processing time, field correction rate (a drift signal)

## Project layout

```
edge/        Flask server, database, features, training, registry, optional server OCR, certificate tool
static/      phone app (index.html, app.js, quality.js, style.css) and dashboard
tools/       seed_demo.py (synthetic test data)
data/        (gitignored) app.db, thumbs/, models/, certs/
```

## Troubleshooting

- **Phone can't open the page:** both devices must be on the same network; check the IP printed by the server; run `allow_firewall.bat` as admin; avoid campus Wi-Fi (client isolation).
- **"camera blocked: open this page over https":** you opened `http://`; use the `https://` address.
- **Camera shows the front lens:** the app requests the back camera; close other apps that are using the camera and reload.
- **OCR stuck at "loading OCR":** the phone needs internet the first time (Tesseract.js downloads from a CDN), or switch Settings → OCR runs on → Laptop.
- **Training error "Need at least …":** collect more labeled frames or receipts; the message says how many.
- **Start over:** stop the server and delete the `data/` folder.
