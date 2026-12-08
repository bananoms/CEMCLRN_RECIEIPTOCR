(() => {
  const $ = (id) => document.getElementById(id);
  let cfg = null;

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts,
      body: opts.body ? JSON.stringify(opts.body) : undefined });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (x, d = 1) => (x == null ? "—" : Number(x).toFixed(d));
  const kb = (x) => (x == null ? "—" : (x / 1024).toFixed(1) + " KB");

  async function overview() {
    const s = await api("/api/stats");
    const labeled = Object.entries(s.frames).filter(([k]) => k !== "unlabeled").reduce((a, [, v]) => a + v, 0);
    const lines = Object.values(s.lines_labeled).reduce((a, v) => a + v, 0);
    const L = s.latency || {};
    const cards = [
      ["Labeled frames", labeled, Object.entries(s.frames).map(([k, v]) => `${k} ${v}`).join(" · ")],
      ["Receipts", s.receipts, s.receipts_synthetic ? `+${s.receipts_synthetic} synthetic` : ""],
      ["Labeled lines", lines, Object.entries(s.lines_labeled).map(([k, v]) => `${k} ${v}`).join(" · ")],
      ["Current models", `${s.current_models.quality || "—"} / ${s.current_models.fields || "—"}`, "quality / fields"],
      ["Phone inference", `${num(L.infer_ms)} ms`, "per frame, average"],
      ["OCR time", `${num(L.ocr_ms, 0)} ms`, "per receipt, average"],
      ["Edge processing", `${num(L.server_ms)} ms`, "field extraction"],
      ["Data sent / receipt", kb(L.payload_bytes), `photo would be ${kb(L.image_bytes)}`],
      ["Field correction rate", s.field_correction_rate == null ? "—" : Math.round(s.field_correction_rate * 100) + "%", "labels that changed a prediction (drift signal)"],
      ["Phone predictions (24 h)", Object.values(s.predictions_last_24h).reduce((a, v) => a + v, 0),
        Object.entries(s.predictions_last_24h).map(([k, v]) => `${k} ${v}`).join(" · ")],
    ];
    $("overview").innerHTML = cards.map(([k, v, sub]) =>
      `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="hint small">${esc(sub)}</div></div>`).join("");
  }

  function metricsHtml(r) {
    const m = r.metrics, cm = m.confusion_matrix;
    const per = Object.entries(m.per_class).map(([k, v]) =>
      `<tr><td>${esc(k)}</td><td>${v.precision}</td><td>${v.recall}</td><td>${v.f1}</td><td>${v.support}</td></tr>`).join("");
    const cmRows = cm.labels.map((l, i) => `<tr><th>${esc(l)}</th>${cm.matrix[i].map((x) => `<td>${x}</td>`).join("")}</tr>`).join("");
    return `<div class="card">
      <b>${esc(r.version)}</b> ${r.promoted ? '<span class="pill cur">now current</span>' : '<span class="pill">kept previous</span>'}
      <p class="hint small">${esc(r.architecture)} · ${r.n_examples} examples (${r.n_train} train / ${r.n_eval} eval) · evaluated on ${esc(m.evaluated_on)}</p>
      <p>Accuracy <b>${m.accuracy}</b> · Macro F1 <b>${m.macro_f1}</b>${m.total_recall != null ? ` · Total recall <b>${m.total_recall}</b>` : ""}</p>
      <div class="row" style="align-items:flex-start;gap:24px">
        <table class="t" style="max-width:420px"><tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>n</th></tr>${per}</table>
        <table class="t cm" style="max-width:420px"><tr><th>true \\ pred</th>${cm.labels.map((l) => `<th>${esc(l)}</th>`).join("")}</tr>${cmRows}</table>
      </div></div>`;
  }

  async function train(kind) {
    $("trainResult").innerHTML = `<p class="hint">Training ${kind} model…</p>`;
    try {
      const r = await api(`/api/train/${kind}`, { method: "POST", body: { include_synthetic: $("synth").checked } });
      $("trainResult").innerHTML = metricsHtml(r);
      refresh();
    } catch (e) { $("trainResult").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  async function registry() {
    const reg = await api("/api/models");
    $("registry").innerHTML = ["quality", "fields"].map((kind) => {
      const rows = reg[kind].versions.slice().reverse().map((v) => `<tr>
        <td>${esc(v.version)} ${v.version === reg[kind].current ? '<span class="pill cur">current</span>' : ""}</td>
        <td>${esc(v.created_at)}</td><td>${v.metrics.accuracy}</td><td>${v.metrics.macro_f1}</td>
        <td>${v.n_examples}${v.include_synthetic ? " (incl. synthetic)" : ""}</td>
        <td>${v.n_params ? v.n_params + " params · " + kb(v.size_bytes_json) : (v.n_features ? v.n_features + " features" : "")}</td>
        <td>${v.version === reg[kind].current ? "" : `<button data-kind="${kind}" data-v="${v.version}">Promote</button>`}</td></tr>`).join("");
      return `<h3>${kind === "quality" ? "Quality model (deployed to phone)" : "Field model (runs on edge)"}</h3>
        <table class="t"><tr><th>version</th><th>created</th><th>accuracy</th><th>macro F1</th><th>examples</th><th>size</th><th></th></tr>
        ${rows || '<tr><td colspan="7" class="hint">No versions yet.</td></tr>'}</table>`;
    }).join("");
    $("registry").querySelectorAll("button[data-v]").forEach((b) => {
      b.onclick = async () => { await api(`/api/models/${b.dataset.kind}/${b.dataset.v}/promote`, { method: "POST", body: {} }); refresh(); };
    });
  }

  async function frames() {
    const rows = await api("/api/frames?unlabeled=1&limit=48");
    const labels = cfg.quality_labels;
    $("frames").innerHTML = rows.map((f) => `<div class="frame" data-id="${f.id}">
        ${f.thumb_url ? `<img src="${f.thumb_url}" data-preview="${f.preview_url || ""}" alt="frame ${f.id}">` : ""}
        <div class="hint small">phone said ${esc(f.predicted || "?")} ${f.confidence != null ? Math.round(f.confidence * 100) + "%" : ""}</div>
        <div class="btns">${labels.map((l) => `<button data-l="${l}">${l}</button>`).join("")}<button data-del="1">delete</button></div>
      </div>`).join("") || `<p class="hint">Nothing to label.</p>`;
    $("frames").querySelectorAll(".frame").forEach((el) => {
      el.querySelectorAll("button").forEach((b) => {
        b.onclick = () => labelFrame(el, b.dataset.del ? null : b.dataset.l);
      });
      const img = el.querySelector("img");
      if (img) img.onclick = () => openViewer(el);
    });
  }

  async function labelFrame(el, label) {
    if (label == null) await api(`/api/frames/${el.dataset.id}`, { method: "DELETE" });
    else await api(`/api/frames/${el.dataset.id}/label`, { method: "POST", body: { label } });
    el.remove(); overview();
  }

  /* Large preview: click a thumbnail. Keys 1-4 = label, D = delete,
   * arrows = previous/next, Esc = close. Labeling moves to the next frame. */
  let viewing = null;
  function openViewer(el) {
    viewing = el;
    const labels = cfg.quality_labels;
    const img = el.querySelector("img");
    const box = $("viewer");
    box.innerHTML = `<div class="viewer-inner">
        <img src="${img.dataset.preview || img.src}" alt="">
        <div class="hint small">${esc(el.querySelector(".hint").textContent)} · frame ${el.dataset.id} · ${img.dataset.preview ? "full camera view" : "small 160×120 frame only (captured before previews were added)"}</div>
        <div class="btns">${labels.map((l, i) => `<button data-l="${l}">${i + 1} · ${l}</button>`).join("")}<button data-del="1">D · delete</button><button data-close="1">Esc · close</button></div>
      </div>`;
    box.hidden = false;
    box.querySelectorAll("button").forEach((b) => {
      b.onclick = (e) => {
        e.stopPropagation();
        if (b.dataset.close) return closeViewer();
        viewerLabel(b.dataset.del ? null : b.dataset.l);
      };
    });
    box.onclick = (e) => { if (e.target === box) closeViewer(); };
  }
  function closeViewer() { $("viewer").hidden = true; viewing = null; }
  async function viewerLabel(label) {
    const el = viewing, next = el.nextElementSibling || el.previousElementSibling;
    await labelFrame(el, label);
    if (next && next.classList.contains("frame")) openViewer(next); else closeViewer();
  }
  document.addEventListener("keydown", (e) => {
    if (!viewing) return;
    const labels = cfg.quality_labels, k = e.key.toLowerCase();
    if (k === "escape") closeViewer();
    else if (k === "d" || k === "delete") viewerLabel(null);
    else if (/^[1-9]$/.test(k) && labels[+k - 1]) viewerLabel(labels[+k - 1]);
    else if (k === "arrowright" && viewing.nextElementSibling) openViewer(viewing.nextElementSibling);
    else if (k === "arrowleft" && viewing.previousElementSibling) openViewer(viewing.previousElementSibling);
  });

  async function receipts() {
    const rows = await api("/api/receipts?limit=50");
    $("receipts").innerHTML = `<table class="t"><tr><th>#</th><th>time</th><th>store</th><th>date</th><th>total</th>
      <th>items</th><th>labeled</th><th>field model</th><th>OCR</th><th>sent</th><th></th></tr>
      ${rows.map((r) => `<tr><td>${r.id}</td><td>${esc(r.created_at)}</td><td>${esc(r.store || "—")}</td><td>${esc(r.date || "—")}</td>
        <td>${num(r.total, 2)}</td><td>${r.items.length}</td><td>${r.n_labeled}/${r.n_lines}${r.n_uncertain ? ` <span class="pill">${r.n_uncertain} unsure</span>` : ""}</td>
        <td>${esc(r.field_model)}</td><td>${esc(r.ocr_mode)} ${r.ocr_ms ? Math.round(r.ocr_ms) + " ms" : ""}</td><td>${kb(r.payload_bytes)}</td>
        <td><button data-open="${r.id}">Label</button> <button data-del="${r.id}">Delete</button></td></tr>`).join("")
        || '<tr><td colspan="11" class="hint">No receipts yet.</td></tr>'}</table>`;
    $("receipts").querySelectorAll("button[data-open]").forEach((b) => { b.onclick = () => openReceipt(b.dataset.open); });
    $("receipts").querySelectorAll("button[data-del]").forEach((b) => {
      b.onclick = async () => { if (confirm("Delete receipt " + b.dataset.del + "?")) { await api(`/api/receipts/${b.dataset.del}`, { method: "DELETE" }); refresh(); } };
    });
  }

  async function openReceipt(id) {
    const r = await api(`/api/receipts/${id}`);
    const thr = cfg.review_threshold;
    const rows = r.lines.map((l) => {
      const chosen = l.label_field || l.pred_field;
      const unsure = !l.label_field && l.pred_conf < thr;
      return `<tr class="${unsure ? "uncertain" : ""}"><td class="txt">${esc(l.text)}</td>
        <td><select data-line="${l.id}">${cfg.field_labels.map((f) => `<option ${f === chosen ? "selected" : ""}>${f}</option>`).join("")}</select></td>
        <td class="conf">${l.label_field ? "labeled" : esc(l.pred_field) + " " + Math.round((l.pred_conf || 0) * 100) + "%"}</td></tr>`;
    }).join("");
    $("receiptDetail").innerHTML = `<div class="card"><b>Receipt ${r.id}</b>
      ${r.thumb_url ? `<div><img src="${r.thumb_url}" style="max-width:240px;border-radius:8px;margin:8px 0"></div>` : ""}
      <table class="lines">${rows}</table>
      <div class="row"><button class="primary" id="saveLabels">Save labels</button><span id="saveMsg" class="hint small"></span></div></div>`;
    $("saveLabels").onclick = async () => {
      const labels = {};
      $("receiptDetail").querySelectorAll("select[data-line]").forEach((s) => { labels[s.dataset.line] = s.value; });
      await api(`/api/receipts/${id}/labels`, { method: "POST", body: { labels } });
      $("saveMsg").textContent = "Saved."; refresh();
    };
    $("receiptDetail").scrollIntoView({ behavior: "smooth" });
  }

  async function refresh() {
    try { await Promise.all([overview(), registry(), receipts()]); }
    catch (e) { $("overview").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  $("tq").onclick = () => train("quality");
  $("tf").onclick = () => train("fields");
  $("refreshFrames").onclick = frames;
  $("clearSynth").onclick = async () => { if (confirm("Delete all synthetic demo data?")) { await api("/api/admin/clear_synthetic", { method: "POST", body: {} }); refresh(); frames(); } };

  (async () => {
    cfg = await api("/api/config");
    await refresh(); await frames();
    setInterval(overview, 10000);
  })();
})();
