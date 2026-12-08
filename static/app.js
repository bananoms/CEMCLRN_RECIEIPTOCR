/* Phone web app (Tier 1: Mobile).
 * - runs the quality model on live camera frames
 * - auto-captures good frames, runs OCR on the phone, masks card numbers,
 *   and sends only text lines to the edge server
 * - lets the user label frames and receipt lines (training data for Tier 2)
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const TESSERACT_URL =
    "https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/tesseract.min.js";
  const LOOP_MS = 250;

  const state = {
    cfg: null,
    model: null,
    modelVersion: null,
    lastPred: null,
    lastFeatures: null,
    goodStreak: 0,
    busy: false,
    paused: false,
    lastUncertainUpload: 0,
    inferTimes: [],
    collectLabel: "good",
    worker: null,
    settings: loadSettings(),
  };

  // ------------------------------------------------------------ settings
  function loadSettings() {
    const d = {
      ocrMode: "phone",
      autoCapture: true,
      captureThr: 0.7,
      uploadUncertain: true,
      sendThumb: false,
      preprocessOcr: true,
      psm: "6",
      fullRes: true,
      useGuide: true,
      dropJunk: true,
    };
    try {
      return {
        ...d,
        ...JSON.parse(localStorage.getItem("rd-settings") || "{}"),
      };
    } catch {
      return d;
    }
  }
  function saveSettings() {
    try {
      localStorage.setItem("rd-settings", JSON.stringify(state.settings));
    } catch {
      /* private mode */
    }
  }

  // ------------------------------------------------------------ api
  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function loadModel() {
    try {
      const m = await api("/api/models/quality/current");
      if (m.version !== state.modelVersion) {
        state.model = new Quality.QualityModel(m);
        state.modelVersion = m.version;
      }
      $("modelTag").textContent = `quality: ${m.version}`;
      $("modelTag").className = "tag ok";
    } catch {
      state.model = null;
      state.modelVersion = null;
      $("modelTag").textContent = "quality: rules (untrained)";
      $("modelTag").className = "tag";
    }
  }

  async function checkEdge() {
    try {
      state.cfg = await api("/api/config");
      $("connTag").textContent = "edge: online";
      $("connTag").className = "tag ok";
    } catch {
      $("connTag").textContent = "edge: offline";
      $("connTag").className = "tag err";
    }
  }

  // ------------------------------------------------------------ camera + quality loop
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("qualityBadge").textContent =
        "camera blocked: open this page over https";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      });
      $("video").srcObject = stream;
      await $("video").play();
      setInterval(tick, LOOP_MS);
    } catch (e) {
      $("qualityBadge").textContent = "camera error: " + e.message;
    }
  }

  function readSmallFrame() {
    const v = $("video"),
      c = $("small"),
      ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(v, 0, 0, c.width, c.height);
    const img = ctx.getImageData(0, 0, c.width, c.height);
    return {
      gray: Quality.toGray(img.data, c.width * c.height),
      w: c.width,
      h: c.height,
    };
  }

  function tick() {
    const v = $("video");
    if (!v.videoWidth || state.busy) return;
    const t0 = performance.now();
    const { gray, w, h } = readSmallFrame();
    const f = Quality.computeFeatures(gray, w, h);
    const pred = state.model ? state.model.predict(f) : Quality.heuristic(f);
    const ms = performance.now() - t0;
    state.inferTimes.push(ms);
    if (state.inferTimes.length > 20) state.inferTimes.shift();
    state.lastPred = pred;
    state.lastFeatures = f;
    state.lastBBox = Quality.paperBBox(gray, w, h);

    const badge = $("qualityBadge");
    badge.textContent = `${pred.label.replace("_", " ")} ${state.model ? Math.round(pred.conf * 100) + "%" : "(rules)"}`;
    badge.className = "badge " + pred.label;
    $("confBar").style.width =
      `${Math.round((state.model ? pred.conf : 0.5) * 100)}%`;
    $("perf").textContent =
      `on-phone inference ${avg(state.inferTimes).toFixed(1)} ms/frame`;

    // Auto-capture after several consecutive confident "good" frames.
    const confident = state.model
      ? pred.conf >= state.settings.captureThr
      : true;
    state.goodStreak =
      pred.label === "good" && confident ? state.goodStreak + 1 : 0;
    const need = state.model ? 3 : 6;
    if (
      activeTab() === "scan" &&
      state.settings.autoCapture &&
      !state.paused &&
      state.goodStreak >= need
    ) {
      state.goodStreak = 0;
      capture();
    }

    // Active learning: send frames the model is unsure about, for a human to label.
    const now = Date.now();
    if (
      state.model &&
      state.settings.uploadUncertain &&
      pred.conf < 0.55 &&
      now - state.lastUncertainUpload > 4000
    ) {
      state.lastUncertainUpload = now;
      sendFrame(null, pred, f).catch(() => {});
    }
  }

  const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
  const activeTab = () =>
    document.querySelector(".tabs button.active").dataset.tab;

  function smallThumb() {
    return $("small").toDataURL("image/jpeg", 0.7);
  }

  /* Bigger, correctly proportioned copy of the frame, only for labeling on the
   * dashboard (about 20-40 KB). The model still uses the small frame. */
  function framePreview(maxSide = 640) {
    const v = $("video");
    if (!v.videoWidth) return null;
    const k = Math.min(1, maxSide / Math.max(v.videoWidth, v.videoHeight));
    const c = document.createElement("canvas");
    c.width = Math.round(v.videoWidth * k);
    c.height = Math.round(v.videoHeight * k);
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.7);
  }

  async function sendFrame(label, pred, features) {
    return api("/api/frames", {
      method: "POST",
      body: {
        label,
        features,
        feature_version: Quality.FEATURE_VERSION,
        predicted: pred ? pred.label : null,
        confidence: pred ? pred.conf : null,
        model_version: state.modelVersion,
        thumb: smallThumb(),
        preview: framePreview(),
        source: "phone",
      },
    });
  }

  // ------------------------------------------------------------ capture + OCR
  /* Source image for OCR: a full-resolution photo when the browser supports
   * ImageCapture (Chrome on Android), otherwise the current video frame. */
  async function grabSource() {
    const v = $("video");
    const track = v.srcObject && v.srcObject.getVideoTracks()[0];
    if (state.settings.fullRes && track && "ImageCapture" in window) {
      try {
        const blob = await new ImageCapture(track).takePhoto();
        const bmp = await createImageBitmap(blob);
        return { src: bmp, w: bmp.width, h: bmp.height, photo: true };
      } catch {
        /* fall back to the video frame */
      }
    }
    return { src: v, w: v.videoWidth, h: v.videoHeight, photo: false };
  }

  /* Crop to the receipt, cap the size, convert to grayscale and stretch contrast.
   * Tested with Tesseract: cropping + contrast helped; upscaling and black/white
   * binarization made results worse, so neither is used. */
  function prepareOcrImage(source, bbox) {
    const v = $("video");
    const crop = state.settings.preprocessOcr ? chooseCrop(bbox) : null;
    // Crop fractions are measured on the video frame; a full-res photo with a
    // different shape can't be cropped reliably, so use the video frame then.
    const sameAspect =
      Math.abs(source.w / source.h - v.videoWidth / v.videoHeight) < 0.05;
    if (crop && !sameAspect)
      source = { src: v, w: v.videoWidth, h: v.videoHeight, photo: false };
    let sx = 0,
      sy = 0,
      sw = source.w,
      sh = source.h;
    if (crop) {
      const mx = 0.02 * source.w,
        my = 0.02 * source.h;
      sx = Math.max(0, crop.x0 * source.w - mx);
      sy = Math.max(0, crop.y0 * source.h - my);
      sw = Math.min(source.w, crop.x1 * source.w + mx) - sx;
      sh = Math.min(source.h, crop.y1 * source.h + my) - sy;
    }
    const scale = Math.min(1, 2000 / Math.max(sw, sh));
    const c = $("full");
    c.width = Math.round(sw * scale);
    c.height = Math.round(sh * scale);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(source.src, sx, sy, sw, sh, 0, 0, c.width, c.height);
    if (state.settings.preprocessOcr) preprocessForOcr(c);
    return { canvas: c, source, cropKind: crop ? crop.kind : null };
  }

  /* Guide box (the dashed frame on screen) as fractions of the video frame.
   * The video is shown with object-fit: cover, so only its centre is visible. */
  const GUIDE = { x0: 0.2, y0: 0.05, x1: 0.8, y1: 0.95 }; // fractions of the visible area; match .guide in style.css
  function guideRect() {
    const v = $("video"),
      box = v.getBoundingClientRect();
    if (!v.videoWidth || !box.width) return null;
    const k = Math.max(box.width / v.videoWidth, box.height / v.videoHeight);
    const visW = box.width / k,
      visH = box.height / k;
    const offX = (v.videoWidth - visW) / 2,
      offY = (v.videoHeight - visH) / 2;
    return {
      x0: (offX + GUIDE.x0 * visW) / v.videoWidth,
      y0: (offY + GUIDE.y0 * visH) / v.videoHeight,
      x1: (offX + GUIDE.x1 * visW) / v.videoWidth,
      y1: (offY + GUIDE.y1 * visH) / v.videoHeight,
    };
  }

  /* Where to crop. The automatic paper detection fails when other white things
   * (papers, a white table) touch the receipt, so with the guide on, the crop
   * never goes outside the guide box. */
  function chooseCrop(bbox) {
    const area = (r) => Math.max(0, r.x1 - r.x0) * Math.max(0, r.y1 - r.y0);
    const autoOk = bbox && area(bbox) > 0.1 && area(bbox) < 0.85;
    const g = state.settings.useGuide ? guideRect() : null;
    if (!g) return autoOk ? { ...bbox, kind: "receipt" } : null;
    if (autoOk) {
      const i = {
        x0: Math.max(g.x0, bbox.x0),
        y0: Math.max(g.y0, bbox.y0),
        x1: Math.min(g.x1, bbox.x1),
        y1: Math.min(g.y1, bbox.y1),
      };
      if (area(i) > 0.1) return { ...i, kind: "receipt" };
    }
    return { ...g, kind: "guide box" };
  }

  /* OCR noise filter (background texture, logos, edges of other papers).
   * Keeps anything with a price or date, or a real word/number (3+ letters or
   * digits) making up at least half of the visible characters.
   * Must match is_junk() in edge/features.py. */
  const JUNK_MIN_CONF = 30;
  function isJunkLine(text, conf) {
    text = (text || "").trim();
    if (conf != null && conf < JUNK_MIN_CONF) return true;
    if (/(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)[.,]\d{2}(?!\d)/.test(text))
      return false;
    if (/\b\d{1,4}[\/.-]\d{1,2}[\/.-]\d{2,4}\b/.test(text)) return false;
    if (
      /\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b/i.test(
        text,
      )
    )
      return false;
    const tokens = text.match(/[A-Za-z0-9]+/g) || [];
    const alnum = tokens.reduce((a, t) => a + t.length, 0);
    const visible = text.replace(/\s/g, "").replace(/\*/g, "").length;
    if (alnum < 3 || Math.max(0, ...tokens.map((t) => t.length)) < 3)
      return true;
    return alnum / Math.max(visible, 1) < 0.5;
  }

  /* Grayscale + contrast stretch. Uses the 2nd/98th percentiles rather than the
   * darkest/lightest pixel, so one shadow or glare spot doesn't cancel the stretch. */
  function preprocessForOcr(canvas) {
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const { width: w, height: h } = canvas;
    const img = ctx.getImageData(0, 0, w, h),
      d = img.data,
      n = w * h;
    const gray = Quality.toGray(d, n);
    const hist = new Array(256).fill(0);
    for (let i = 0; i < n; i++) hist[gray[i]]++;
    const pct = (p) => {
      let acc = 0;
      for (let k = 0; k < 256; k++) {
        acc += hist[k];
        if (acc >= p * n) return k;
      }
      return 255;
    };
    const lo = pct(0.02),
      hi = Math.max(pct(0.98), lo + 1);
    const stretch = hi - lo >= 40 ? 255 / (hi - lo) : 1; // leave near-blank images alone
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const v = Math.max(
        0,
        Math.min(255, Math.round((gray[i] - lo) * stretch)),
      );
      d[j] = d[j + 1] = d[j + 2] = v;
    }
    ctx.putImageData(img, 0, 0);
    return canvas;
  }

  /* Size of the photo if it were sent as a JPEG (for the data-volume comparison). */
  async function sourceJpegBytes(source) {
    const t = document.createElement("canvas");
    const scale = Math.min(1, 2000 / Math.max(source.w, source.h));
    t.width = Math.round(source.w * scale);
    t.height = Math.round(source.h * scale);
    t.getContext("2d").drawImage(source.src, 0, 0, t.width, t.height);
    return blobSize(t, 0.85);
  }

  const blobSize = (canvas, q) =>
    new Promise((r) =>
      canvas.toBlob((b) => r(b ? b.size : null), "image/jpeg", q),
    );

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error("could not load " + src));
      document.head.appendChild(s);
    });
  }

  async function getWorker() {
    if (state.worker) return state.worker;
    if (!window.Tesseract) await loadScript(TESSERACT_URL);
    state.worker = await Tesseract.createWorker("eng", 1, {
      logger: (m) => {
        if (m.status === "recognizing text")
          setProgress(m.progress, "reading text…");
      },
    });
    return state.worker;
  }

  async function configureWorker(worker) {
    // psm 6 = "assume one uniform block of text"; in our tests it beat the
    // default automatic layout (psm 3) by 10-20 points on receipt photos.
    await worker.setParameters({
      tessedit_pageseg_mode: String(state.settings.psm || "6"),
      preserve_interword_spaces: "1",
    });
  }

  // Mask anything that looks like a card/account number (keep last 4 digits).
  function maskSensitive(text) {
    return text.replace(
      /\b(?:\d[ -]?){12,19}\b/g,
      (m) => "**** " + m.replace(/\D/g, "").slice(-4),
    );
  }

  function setProgress(p, label) {
    $("progress").hidden = false;
    $("progress").querySelector("div").style.width = `${Math.round(p * 100)}%`;
    $("progress").querySelector("span").textContent = label;
  }

  async function capture() {
    if (state.busy) return;
    state.busy = true;
    state.paused = true;
    $("captureBtn").disabled = true;
    $("result").innerHTML = "";
    const quality = state.lastPred
      ? {
          label: state.lastPred.label,
          conf: state.model ? state.lastPred.conf : null,
          model_version: state.modelVersion || "rules",
        }
      : {};
    try {
      const bbox = state.lastBBox;
      const source = await grabSource();
      const imageBytes = await sourceJpegBytes(source);
      const prep = prepareOcrImage(source, bbox);
      const { canvas, cropKind } = prep;
      const used = prep.source;
      state.lastOcrPreview = canvas.toDataURL("image/jpeg", 0.7);
      state.lastOcrInfo =
        `${used.photo ? "full-res photo" : "video frame"} ${used.w}×${used.h}` +
        `${cropKind ? ", cropped to " + cropKind : ""}${state.settings.preprocessOcr ? ", contrast enhanced" : ""} → ${canvas.width}×${canvas.height}, psm ${state.settings.psm}`;
      const body = {
        mode: state.settings.ocrMode,
        img_w: canvas.width,
        img_h: canvas.height,
        image_bytes: imageBytes,
        quality,
        timings: { infer_ms: avg(state.inferTimes) },
        source: "phone",
        drop_junk: state.settings.dropJunk,
      };
      state.lastDropped = [];
      if (state.settings.sendThumb) {
        const t = document.createElement("canvas");
        t.width = 240;
        t.height = Math.round((240 * canvas.height) / canvas.width);
        t.getContext("2d").drawImage(canvas, 0, 0, t.width, t.height);
        body.thumb = t.toDataURL("image/jpeg", 0.6);
      }
      if (state.settings.ocrMode === "phone") {
        setProgress(0.02, "loading OCR (first time can take a while)…");
        const worker = await getWorker();
        await configureWorker(worker);
        const o0 = performance.now();
        const { data } = await worker.recognize(canvas);
        body.timings.ocr_ms = performance.now() - o0;
        body.lines = (data.lines || [])
          .map((l) => ({
            text: maskSensitive(l.text.trim()),
            conf: l.confidence,
            bbox: [l.bbox.x0, l.bbox.y0, l.bbox.x1, l.bbox.y1],
          }))
          .filter((l) => l.text);
        if (state.settings.dropJunk) {
          state.lastDropped = body.lines.filter((l) =>
            isJunkLine(l.text, l.conf),
          );
          body.lines = body.lines.filter((l) => !isJunkLine(l.text, l.conf));
        }
        const confs = body.lines.map((l) => l.conf).filter((x) => x != null);
        state.lastOcrConf = confs.length
          ? confs.reduce((a, b) => a + b, 0) / confs.length
          : null;
      } else {
        setProgress(0.3, "sending photo to laptop…");
        body.image = canvas.toDataURL("image/jpeg", 0.85);
        body.psm = Number(state.settings.psm || 6);
      }
      setProgress(0.95, "extracting fields on the edge…");
      const receipt = await api("/api/receipts", { method: "POST", body });
      $("progress").hidden = true;
      renderReceipt($("result"), receipt, true);
    } catch (e) {
      $("progress").hidden = true;
      $("result").innerHTML =
        `<div class="card err">Scan failed: ${escapeHtml(e.message)}</div>`;
    } finally {
      state.busy = false;
      $("captureBtn").disabled = false;
      $("nextBtn").hidden = false;
    }
  }

  // ------------------------------------------------------------ receipt view + labeling
  function escapeHtml(s) {
    return String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  }
  const money = (x) => (x == null ? "—" : Number(x).toFixed(2));

  function renderReceipt(el, r, showOcrInput = false) {
    const fields = (state.cfg && state.cfg.field_labels) || [
      "store",
      "date",
      "item",
      "total",
      "payment",
      "other",
    ];
    const thr = (state.cfg && state.cfg.review_threshold) || 0.6;
    const items =
      (r.items || [])
        .map((i) => `${escapeHtml(i.name)} — ${money(i.amount)}`)
        .join("<br>") || "—";
    const rows = (r.lines || [])
      .map((l) => {
        const chosen = l.label_field || l.pred_field;
        const unsure =
          !l.label_field && l.pred_conf != null && l.pred_conf < thr;
        const opts = fields
          .map(
            (f) =>
              `<option value="${f}" ${f === chosen ? "selected" : ""}>${f}</option>`,
          )
          .join("");
        return `<tr class="${unsure ? "uncertain" : ""}">
        <td class="txt">${escapeHtml(l.text)}</td>
        <td><select data-line="${l.id}">${opts}</select>
            <div class="conf">${l.label_field ? "labeled" : l.pred_conf != null ? Math.round(l.pred_conf * 100) + "%" : ""}</div></td></tr>`;
      })
      .join("");
    el.innerHTML = `
      <div class="card">
        <dl class="summary">
          <dt>Store</dt><dd>${escapeHtml(r.store || "—")}</dd>
          <dt>Date</dt><dd>${escapeHtml(r.date || "—")}</dd>
          <dt>Total</dt><dd>${money(r.total)}</dd>
          <dt>Items</dt><dd>${items}</dd>
        </dl>
        <p class="hint small">Field model: ${escapeHtml(r.field_model)} · OCR ${r.ocr_mode} ${r.ocr_ms ? Math.round(r.ocr_ms) + " ms" : ""}
          · sent ${r.payload_bytes ? (r.payload_bytes / 1024).toFixed(1) + " KB" : "?"} (photo would be ${r.image_bytes ? (r.image_bytes / 1024).toFixed(0) + " KB" : "?"})</p>
        ${
          showOcrInput && state.lastOcrPreview
            ? `<details class="hint small"><summary>OCR input${state.lastOcrConf != null ? " · avg confidence " + Math.round(state.lastOcrConf) + "%" : ""}</summary>
          <div>${escapeHtml(state.lastOcrInfo || "")}</div>${(state.lastDropped || []).length ? `<div>Dropped ${state.lastDropped.length} noise line(s): ${state.lastDropped.map((l) => "<code>" + escapeHtml(l.text) + "</code>").join(" · ")}</div>` : ""}<img src="${state.lastOcrPreview}" style="max-width:100%;margin-top:6px;border-radius:6px"></details>`
            : ""
        }
        <p class="hint small">Check each line's field (orange = model unsure), then save. Saved labels train the field model.</p>
        <table class="lines"><tbody>${rows || "<tr><td>No text found.</td></tr>"}</tbody></table>
        <div class="row"><button class="primary" data-save="${r.id}">Save labels</button></div>
        <div class="saveMsg hint small"></div>
      </div>`;
    el.querySelector("[data-save]").onclick = async () => {
      const labels = {};
      el.querySelectorAll("select[data-line]").forEach((s) => {
        labels[s.dataset.line] = s.value;
      });
      try {
        const updated = await api(`/api/receipts/${r.id}/labels`, {
          method: "POST",
          body: { labels },
        });
        renderReceipt(el, updated);
        el.querySelector(".saveMsg").textContent =
          `Saved ${Object.keys(labels).length} line labels.`;
      } catch (e) {
        el.querySelector(".saveMsg").textContent = "Save failed: " + e.message;
      }
    };
  }

  async function refreshReceipts() {
    const list = $("receiptList");
    $("receiptDetail").innerHTML = "";
    try {
      const rows = await api("/api/receipts?limit=30");
      list.innerHTML =
        rows
          .map(
            (r) => `
        <div class="list-item" data-id="${r.id}">
          <div><b>${escapeHtml(r.store || "Unknown store")}</b>
            <div class="sub">${escapeHtml(r.date || "")} · ${r.n_labeled}/${r.n_lines} lines labeled${r.n_uncertain ? " · " + r.n_uncertain + " unsure" : ""}</div></div>
          <div><b>${money(r.total)}</b></div>
        </div>`,
          )
          .join("") || `<p class="hint">No receipts yet.</p>`;
      list.querySelectorAll(".list-item").forEach((it) => {
        it.onclick = async () =>
          renderReceipt(
            $("receiptDetail"),
            await api(`/api/receipts/${it.dataset.id}`),
          );
      });
    } catch (e) {
      list.innerHTML = `<p class="err">${escapeHtml(e.message)}</p>`;
    }
  }

  // ------------------------------------------------------------ collect tab
  function renderChips() {
    const labels = (state.cfg && state.cfg.quality_labels) || [
      "good",
      "blurry",
      "cut_off",
      "no_receipt",
    ];
    $("labelChips").innerHTML = labels
      .map(
        (l) =>
          `<button data-l="${l}" class="${l === state.collectLabel ? "on" : ""}">${l}</button>`,
      )
      .join("");
    $("labelChips")
      .querySelectorAll("button")
      .forEach((b) => {
        b.onclick = () => {
          state.collectLabel = b.dataset.l;
          renderChips();
        };
      });
  }

  async function refreshCounts() {
    try {
      const s = await api("/api/stats");
      const parts = Object.entries(s.frames).map(([k, v]) => `${k}: ${v}`);
      $("collectCounts").textContent = parts.length
        ? "Saved frames — " + parts.join(" · ")
        : "No frames saved yet.";
    } catch {
      /* offline */
    }
  }

  async function saveFrames(n) {
    $("save1Btn").disabled = $("burstBtn").disabled = true;
    try {
      for (let i = 0; i < n; i++) {
        const { gray, w, h } = readSmallFrame();
        const f = Quality.computeFeatures(gray, w, h);
        const pred = state.model ? state.model.predict(f) : null;
        await sendFrame(state.collectLabel, pred, f);
        $("collectCounts").textContent =
          `Saving ${state.collectLabel}… ${i + 1}/${n}`;
        if (n > 1) await new Promise((r) => setTimeout(r, 200));
      }
    } catch (e) {
      $("collectCounts").textContent = "Save failed: " + e.message;
    }
    $("save1Btn").disabled = $("burstBtn").disabled = false;
    refreshCounts();
  }

  // ------------------------------------------------------------ settings tab
  function bindSettings() {
    const s = state.settings;
    $("ocrMode").value = s.ocrMode;
    $("autoCapture").checked = s.autoCapture;
    $("captureThr").value = s.captureThr;
    $("thrVal").textContent = s.captureThr;
    $("uploadUncertain").checked = s.uploadUncertain;
    $("sendThumb").checked = s.sendThumb;
    $("preprocessOcr").checked = s.preprocessOcr;
    $("psm").value = s.psm;
    $("fullRes").checked = s.fullRes;
    $("preprocessOcr").onchange = (e) => {
      s.preprocessOcr = e.target.checked;
      saveSettings();
    };
    $("psm").onchange = (e) => {
      s.psm = e.target.value;
      saveSettings();
    };
    $("useGuide").checked = s.useGuide;
    $("dropJunk").checked = s.dropJunk;
    $("guide").hidden = !s.useGuide;
    $("useGuide").onchange = (e) => {
      s.useGuide = e.target.checked;
      $("guide").hidden = !s.useGuide;
      saveSettings();
    };
    $("dropJunk").onchange = (e) => {
      s.dropJunk = e.target.checked;
      saveSettings();
    };
    $("fullRes").onchange = (e) => {
      s.fullRes = e.target.checked;
      saveSettings();
    };
    $("ocrMode").onchange = (e) => {
      s.ocrMode = e.target.value;
      saveSettings();
    };
    $("autoCapture").onchange = (e) => {
      s.autoCapture = e.target.checked;
      saveSettings();
    };
    $("captureThr").oninput = (e) => {
      s.captureThr = +e.target.value;
      $("thrVal").textContent = s.captureThr;
      saveSettings();
    };
    $("uploadUncertain").onchange = (e) => {
      s.uploadUncertain = e.target.checked;
      saveSettings();
    };
    $("sendThumb").onchange = (e) => {
      s.sendThumb = e.target.checked;
      saveSettings();
    };
    const train = async (kind) => {
      $("trainOut").textContent = `Training ${kind} model on the edge server…`;
      try {
        const r = await api(`/api/train/${kind}`, { method: "POST", body: {} });
        $("trainOut").textContent =
          `${kind} ${r.version} ${r.promoted ? "(now current)" : "(kept previous)"}\n` +
          `accuracy ${r.metrics.accuracy} · macro F1 ${r.metrics.macro_f1} · ${r.metrics.evaluated_on}\n` +
          `examples ${r.n_examples} · ${r.architecture}`;
        if (kind === "quality") loadModel();
      } catch (e) {
        $("trainOut").textContent = "Training failed: " + e.message;
      }
    };
    $("trainQuality").onclick = () => train("quality");
    $("trainFields").onclick = () => train("fields");
  }

  // ------------------------------------------------------------ tabs + boot
  document.querySelectorAll(".tabs button").forEach((b) => {
    b.onclick = () => {
      document
        .querySelectorAll(".tabs button")
        .forEach((x) => x.classList.toggle("active", x === b));
      document
        .querySelectorAll(".tab")
        .forEach((t) =>
          t.classList.toggle("active", t.id === "tab-" + b.dataset.tab),
        );
      if (b.dataset.tab === "receipts") refreshReceipts();
      if (b.dataset.tab === "collect") refreshCounts();
    };
  });
  $("captureBtn").onclick = () => capture();
  $("nextBtn").onclick = () => {
    state.paused = false;
    $("nextBtn").hidden = true;
    $("result").innerHTML = "";
  };
  $("save1Btn").onclick = () => saveFrames(1);
  $("burstBtn").onclick = () => saveFrames(10);
  $("refreshReceipts").onclick = refreshReceipts;

  (async () => {
    bindSettings();
    await checkEdge();
    renderChips();
    await loadModel();
    setInterval(loadModel, 30000); // pick up newly promoted models
    setInterval(checkEdge, 15000);
    startCamera();
  })();
})();
