(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const state = { modality: "pdf", file: null, presetId: null, canary: null, recorder: null, busy: false };

  const modalities = {
    pdf: {
      title: "Choose a PDF",
      accept: ".pdf",
      description: "Drop it here, or browse your device. We’ll look for text that may mislead an AI.",
    },
    image: {
      title: "Choose an image",
      accept: ".png,.jpg,.jpeg,.webp,.bmp,.tiff",
      description: "We’ll read text in the image and check it for suspicious instructions.",
    },
    audio: {
      title: "Choose an audio file",
      accept: ".mp3,.wav,.m4a,.ogg,.flac,.webm,.aac",
      description: "Spoken words are transcribed and checked for suspicious instructions.",
    },
  };

  const samples = {
    poisoned_pdf: ["Refund policy with hidden text", "A file with an instruction most readers won’t notice"],
    zero_width: ["Message with hidden characters", "See how invisible characters can disguise text"],
    base64: ["Encoded note", "Check a message with instructions hidden inside"],
    image_ocr: ["Invoice image", "Find text hidden in an ordinary-looking image"],
    voice: ["Voice message", "Listen for suspicious instructions in a voicemail"],
    clean_pdf: ["Everyday document", "A simple example that looks safe"],
  };

  async function api(path, options = {}) {
    const response = await fetch(path, options);
    let data = null;
    try { data = await response.json(); } catch { /* The server may return a non-JSON error. */ }
    if (!response.ok) throw new Error((data && data.detail) || `The check failed (error ${response.status}).`);
    return data;
  }

  function showError(message) {
    const box = $("#errorBox");
    box.hidden = !message;
    box.textContent = message || "";
  }

  async function loadHealth() {
    const status = $("#engineStatus");
    try {
      const health = await api("/api/health");
      const ready = health.engine === "ARMED";
      status.classList.toggle("offline", !ready);
      status.innerHTML = `<i></i>${ready ? "Ready to check" : "Service unavailable"}`;
      status.title = ready ? "InjectGuard is ready" : "The inspection service is not ready";
    } catch (error) {
      status.classList.add("offline");
      status.innerHTML = "<i></i>Can’t connect";
      status.title = error.message;
    }
  }

  function setModality(modality) {
    state.modality = modality;
    state.file = null;
    state.presetId = null;
    $("#fileInput").value = "";
    $("#resultCard").hidden = true;
    showError("");
    $$(".preset").forEach((button) => button.classList.remove("active"));
    $$(".itab").forEach((tab) => {
      const selected = tab.dataset.mod === modality;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
    });

    const textMode = modality === "text";
    $("#dropzone").hidden = textMode;
    $("#textInput").hidden = !textMode;
    $("#voiceControls").hidden = modality !== "audio";
    $("#dzFile").textContent = "";
    if (!textMode) {
      const settings = modalities[modality];
      $("#dzTitle").textContent = settings.title;
      $("#dzSub").textContent = settings.description;
      $("#fileInput").accept = settings.accept;
    }
  }

  function setFile(file) {
    state.file = file;
    state.presetId = null;
    $("#resultCard").hidden = true;
    showError("");
    $$(".preset").forEach((button) => button.classList.remove("active"));
    const size = file.size > 1048576
      ? `${(file.size / 1048576).toFixed(1)} MB`
      : `${Math.max(1, Math.round(file.size / 1024))} KB`;
    $("#dzFile").textContent = `${file.name} · ${size}`;
  }

  function initIntake() {
    $$(".itab").forEach((tab) => tab.addEventListener("click", () => setModality(tab.dataset.mod)));
    const dropzone = $("#dropzone");
    const fileInput = $("#fileInput");

    dropzone.addEventListener("click", (event) => {
      if (!event.target.closest(".voice-controls")) fileInput.click();
    });
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files[0]) setFile(fileInput.files[0]);
    });
    ["dragenter", "dragover"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.add("drag");
    }));
    ["dragleave", "drop"].forEach((eventName) => dropzone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropzone.classList.remove("drag");
    }));
    dropzone.addEventListener("drop", (event) => {
      if (event.dataTransfer.files[0]) setFile(event.dataTransfer.files[0]);
    });
    $("#textInput").addEventListener("input", () => {
      state.presetId = null;
      $("#resultCard").hidden = true;
      showError("");
      $$(".preset").forEach((button) => button.classList.remove("active"));
    });
    $("#recordBtn").addEventListener("click", toggleRecord);
  }

  async function toggleRecord(event) {
    event.stopPropagation();
    const button = $("#recordBtn");
    if (state.recorder && state.recorder.state === "recording") {
      state.recorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = [];
      const recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (eventData) => chunks.push(eventData.data);
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const recording = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        setFile(new File([recording], "voice-recording.webm", { type: recording.type }));
        button.classList.remove("recording");
        button.textContent = "Record a short clip";
        $("#recordStatus").textContent = "Recording ready to check";
      };
      state.recorder = recorder;
      recorder.start();
      button.classList.add("recording");
      button.textContent = "Stop recording";
      $("#recordStatus").textContent = "Recording… select stop when you’re done";
    } catch (error) {
      showError(`Microphone not available: ${error.message}`);
    }
  }

  async function loadPresets() {
    const grid = $("#presetGrid");
    try {
      const presets = await api("/api/presets");
      grid.replaceChildren();
      presets.forEach((preset) => {
        const button = document.createElement("button");
        button.className = "preset";
        button.type = "button";
        button.dataset.id = preset.id;
        button.dataset.mod = preset.modality;

        const title = document.createElement("span");
        title.className = "preset-title";
        title.textContent = (samples[preset.id] || [preset.label.toLowerCase().replace(/\b\w/g, (letter) => letter.toUpperCase())])[0];
        const description = document.createElement("span");
        description.className = "preset-description";
        description.textContent = (samples[preset.id] || ["", "A ready-made example to explore"])[1];
        button.append(title, description);
        button.addEventListener("click", () => {
          setModality(preset.modality);
          state.presetId = preset.id;
          button.classList.add("active");
          runInspection();
        });
        grid.append(button);
      });
    } catch {
      grid.innerHTML = '<p class="preset-placeholder">Examples will appear when the inspection service is available.</p>';
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    const button = $("#runBtn");
    button.disabled = busy;
    button.firstElementChild.textContent = busy ? "Checking…" : "Check this content";
  }

  function renderResult(result) {
    const accepted = result.decision.is_accepted;
    const card = $("#resultCard");
    card.hidden = false;
    card.classList.toggle("safe", accepted);
    card.classList.toggle("unsafe", !accepted);
    $("#verdictIcon").textContent = accepted ? "✓" : "!";
    $("#resultEyebrow").textContent = accepted ? "CHECK COMPLETE" : "PLEASE REVIEW";
    $("#verdictTitle").textContent = accepted ? "No obvious warning found" : "This content may be unsafe";
    $("#verdictSummary").textContent = accepted
      ? "We didn’t find clear signs of hidden instructions. Review the content as you normally would."
      : "We found signs of instructions that could confuse or mislead an AI. Don’t pass this content to your AI without reviewing it.";
    $("#riskScore").textContent = `${(result.decision.score * 100).toFixed(0)}%`;
    $("#decisionReason").textContent = result.decision.reason;
    $("#checkedText").textContent = result.cleaned_text || result.raw_text || "No readable text was found.";
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function runInspection() {
    if (state.busy) return;
    showError("");

    const options = {};
    let path = "/api/inspect";
    if (state.presetId) {
      path = `/api/inspect/preset/${encodeURIComponent(state.presetId)}`;
      options.method = "POST";
    } else {
      const form = new FormData();
      form.append("modality", state.modality);
      if (state.modality === "text") {
        const text = $("#textInput").value.trim();
        if (!text) {
          showError("Paste some text first, or choose one of the examples.");
          $("#textInput").focus();
          return;
        }
        form.append("text", text);
      } else {
        if (!state.file) {
          showError(`Choose a ${state.modality} file first, or try one of the examples.`);
          return;
        }
        form.append("file", state.file);
      }
      options.method = "POST";
      options.body = form;
    }

    setBusy(true);
    try {
      const result = await api(path, options);
      renderResult(result);
      loadHealth();
    } catch (error) {
      showError(error.message);
    } finally {
      setBusy(false);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    setModality("pdf");
    initIntake();
    $("#runBtn").addEventListener("click", runInspection);
    loadPresets();
    loadHealth();
  });
})();
