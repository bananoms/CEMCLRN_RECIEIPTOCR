/* Tier 1 (Mobile) quality model: computes 13 image features from a small
 * grayscale frame and runs the tiny MLP that the edge server trained.
 * Feature order MUST match edge/config.py (QUALITY_FEATURE_VERSION = "qf1"). */
(function (global) {
  const FEATURE_VERSION = "qf1";
  const FEATURE_NAMES = [
    "mean", "std", "laplacian_var", "edge_density", "mean_gradient", "bright_frac",
    "dark_frac", "otsu", "border_bright", "center_bright", "bbox_area", "bbox_touch", "row_cv",
  ];
  const EDGE_T = 100;

  function otsu(hist, total) {
    let sum = 0;
    for (let i = 0; i < 256; i++) sum += i * hist[i];
    let sumB = 0, wB = 0, best = 0, thr = 127;
    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB, mF = (sum - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > best) { best = between; thr = t; }
    }
    return thr;
  }

  /* gray: Uint8Array/Uint8ClampedArray of length w*h (0..255). Returns 13 numbers. */
  function computeFeatures(gray, w, h) {
    const n = w * h;
    const hist = new Array(256).fill(0);
    let s = 0, s2 = 0, bright = 0, dark = 0;
    for (let i = 0; i < n; i++) {
      const v = gray[i];
      hist[v | 0]++;
      s += v; s2 += v * v;
      if (v > 170) bright++;
      if (v < 70) dark++;
    }
    const mean = s / n;
    const std = Math.sqrt(Math.max(s2 / n - mean * mean, 0));
    const thr = otsu(hist, n);

    // Laplacian variance (blur) and Sobel edges, interior pixels only.
    let ls = 0, ls2 = 0, cnt = 0, edges = 0, gsum = 0;
    const edgeMap = new Uint8Array(n);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const lap = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w];
        ls += lap; ls2 += lap * lap; cnt++;
        const gx = (gray[i - w + 1] + 2 * gray[i + 1] + gray[i + w + 1]) - (gray[i - w - 1] + 2 * gray[i - 1] + gray[i + w - 1]);
        const gy = (gray[i + w - 1] + 2 * gray[i + w] + gray[i + w + 1]) - (gray[i - w - 1] + 2 * gray[i - w] + gray[i - w + 1]);
        const mag = Math.abs(gx) + Math.abs(gy);
        gsum += mag;
        if (mag > EDGE_T) { edges++; edgeMap[i] = 1; }
      }
    }
    const lapMean = ls / cnt;
    const lapVar = Math.max(ls2 / cnt - lapMean * lapMean, 0);

    // Bright (paper) mask from Otsu threshold.
    const ring = 4;
    let borderB = 0, borderN = 0, centerB = 0, centerN = 0;
    const rowCount = new Array(h).fill(0), colCount = new Array(w).fill(0);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const on = gray[y * w + x] > thr ? 1 : 0;
        rowCount[y] += on; colCount[x] += on;
        if (x < ring || y < ring || x >= w - ring || y >= h - ring) { borderN++; borderB += on; }
        if (x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4) { centerN++; centerB += on; }
      }
    }
    let r0 = -1, r1 = -1, c0 = -1, c1 = -1;
    for (let y = 0; y < h; y++) if (rowCount[y] > 0.15 * w) { if (r0 < 0) r0 = y; r1 = y; }
    for (let x = 0; x < w; x++) if (colCount[x] > 0.15 * h) { if (c0 < 0) c0 = x; c1 = x; }
    let bboxArea = 0, touch = 0, rowCv = 0;
    if (r0 >= 0 && c0 >= 0) {
      bboxArea = ((r1 - r0 + 1) * (c1 - c0 + 1)) / n;
      touch = ((r0 <= 2) + (r1 >= h - 3) + (c0 <= 2) + (c1 >= w - 3)) / 4;
      // Text-line structure: how much edge counts vary from row to row inside the paper.
      const rows = [];
      for (let y = r0; y <= r1; y++) {
        let e = 0;
        for (let x = c0; x <= c1; x++) e += edgeMap[y * w + x];
        rows.push(e);
      }
      const m = rows.reduce((a, b) => a + b, 0) / rows.length;
      if (m > 0) {
        const v = rows.reduce((a, b) => a + (b - m) * (b - m), 0) / rows.length;
        rowCv = Math.min(Math.sqrt(v) / m, 5) / 5;
      }
    }
    return [
      mean / 255, std / 255, Math.log1p(lapVar) / 10, edges / cnt, gsum / cnt / 255,
      bright / n, dark / n, thr / 255, borderB / borderN, centerB / centerN,
      bboxArea, touch, rowCv,
    ];
  }

  /* Bounding box of the bright paper region, as fractions of the frame
   * ({x0, y0, x1, y1} in 0..1), or null if no paper is found. Used to crop the
   * full-resolution photo before OCR. Does not change the model features. */
  function paperBBox(gray, w, h) {
    const hist = new Array(256).fill(0);
    for (let i = 0; i < w * h; i++) hist[gray[i] | 0]++;
    const thr = otsu(hist, w * h);
    const rowCount = new Array(h).fill(0), colCount = new Array(w).fill(0);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (gray[y * w + x] > thr) { rowCount[y]++; colCount[x]++; }
    let r0 = -1, r1 = -1, c0 = -1, c1 = -1;
    for (let y = 0; y < h; y++) if (rowCount[y] > 0.15 * w) { if (r0 < 0) r0 = y; r1 = y; }
    for (let x = 0; x < w; x++) if (colCount[x] > 0.15 * h) { if (c0 < 0) c0 = x; c1 = x; }
    if (r0 < 0 || c0 < 0) return null;
    return { x0: c0 / w, y0: r0 / h, x1: (c1 + 1) / w, y1: (r1 + 1) / h };
  }

  /* Convert RGBA ImageData pixels to grayscale. */
  function toGray(rgba, n) {
    const g = new Uint8ClampedArray(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    return g;
  }

  /* Runs the MLP exported by edge/training.py (StandardScaler -> Dense+ReLU -> output). */
  class QualityModel {
    constructor(json) {
      if (json.feature_version !== FEATURE_VERSION) throw new Error("Feature version mismatch: " + json.feature_version);
      this.json = json;
      this.version = json.version;
      this.classes = json.classes;
    }
    predict(features) {
      const j = this.json;
      let a = features.map((x, i) => (x - j.mean[i]) / (j.scale[i] || 1));
      j.layers.forEach((layer, li) => {
        const out = new Array(layer.b.length).fill(0);
        for (let o = 0; o < out.length; o++) {
          let z = layer.b[o];
          for (let k = 0; k < a.length; k++) z += a[k] * layer.W[k][o];
          out[o] = z;
        }
        const last = li === j.layers.length - 1;
        a = last ? out : out.map((z) => Math.max(0, z));
      });
      let probs;
      if (j.out_activation === "logistic") {          // 2 classes -> one sigmoid unit
        const p1 = 1 / (1 + Math.exp(-a[0]));
        probs = [1 - p1, p1];
      } else {                                         // softmax
        const m = Math.max(...a);
        const e = a.map((z) => Math.exp(z - m));
        const sum = e.reduce((x, y) => x + y, 0);
        probs = e.map((z) => z / sum);
      }
      let k = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[k]) k = i;
      return { label: this.classes[k], conf: probs[k], probs: Object.fromEntries(this.classes.map((c, i) => [c, probs[i]])) };
    }
  }

  /* Hand-written fallback used before any model has been trained. */
  function heuristic(f) {
    const [mean, std, lap, edge, , , , , border, center, area, touch] = f;
    if (area < 0.08 || center < 0.2 || edge < 0.01) return { label: "no_receipt", conf: 0.5 };
    if (touch >= 0.5 || border > 0.6) return { label: "cut_off", conf: 0.5 };
    if (lap < 0.55 || edge < 0.03) return { label: "blurry", conf: 0.5 };
    return { label: "good", conf: 0.5 };
  }

  const api = { FEATURE_VERSION, FEATURE_NAMES, computeFeatures, paperBBox, toGray, QualityModel, heuristic };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.Quality = api;
})(typeof window !== "undefined" ? window : globalThis);
