/* Voice dictation in the composer: records audio, resamples to 16 kHz mono WAV, and inserts or sends text. */
(() => {
  const METER_MS = 75, MAX_LEVELS = 200, MAX_DURATION_S = 180, MIN_DURATION_S = 0.3;
  const DEAD_MIC_PEAK = 0.0004, TARGET_RATE = 16000, MIC_KEY = "freehand.dictationMic";
  const MIME_CANDIDATES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", ""];
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;

  const composer = $("composer"), voiceBar = $("voice-bar"), canvas = $("voice-wave");
  const cancelBtn = $("voice-cancel"), stopBtn = $("voice-stop"), sendBtn = $("voice-send"), dictateBtn = $("dictate");
  if (!composer || !voiceBar || !canvas || !cancelBtn || !stopBtn || !sendBtn || !dictateBtn) return;

  let state = "idle", transcribeIntent = "insert", active = null, savedSelection = null;
  let levels = [], lastSampleMs = 0, barColor = "#ededef";
  let rafId = 0, meterTimer = 0, autoStopTimer = 0, heightTimer = 0;
  let mediaStream = null, meterStream = null, mediaRecorder = null, activeChunks = [];
  let liveContext = null, muteGain = null, analyser = null, analyserBuf = null, activeMicLabel = "";

  const quiet = (fn) => { try { fn(); } catch {} };
  const newAudioCtx = () => {
    const ctx = AudioCtx ? new AudioCtx() : null;
    if (ctx?.state === "suspended") ctx.resume().catch(() => {});
    return ctx;
  };
  const spinnerIcon = () => {
    const s = icon("spinner");
    s.classList.add("voice-spin");
    return s;
  };

  cancelBtn.replaceChildren(icon("close"));
  dictateBtn.replaceChildren(icon("mic"));

  const clearHeightAnim = () => {
    clearTimeout(heightTimer);
    heightTimer = 0;
    composer.classList.remove("animating-height");
    composer.style.height = "";
  };

  const transitionComposer = (mutate) => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const wasDictating = composer.classList.contains("is-dictating");
    const fromH = composer.getBoundingClientRect().height;
    clearHeightAnim();
    mutate();
    if (reduced || wasDictating === composer.classList.contains("is-dictating") || fromH <= 0) return;
    const toH = composer.getBoundingClientRect().height;
    if (Math.abs(fromH - toH) < 1.5) return;
    composer.style.height = `${fromH}px`;
    composer.classList.add("animating-height");
    void composer.offsetHeight;
    composer.style.height = `${toH}px`;
    heightTimer = setTimeout(clearHeightAnim, 220);
  };

  composer.addEventListener("transitionend", (event) => {
    if (event.target === composer && event.propertyName === "height") clearHeightAnim();
  });

  const apply = () => {
    const inBar = state === "recording" || state === "transcribing";
    composer.classList.toggle("is-dictating", inBar);
    voiceBar.hidden = !inBar;
    if (!inBar) { cancelAnimationFrame(rafId); rafId = 0; }
    dictateBtn.hidden = view.overview?.dictation_enabled === false && state === "idle";
    const busy = state === "transcribing";
    stopBtn.disabled = sendBtn.disabled = busy;
    stopBtn.replaceChildren(busy && transcribeIntent === "insert" ? spinnerIcon() : icon("stop"));
    sendBtn.replaceChildren(busy && transcribeIntent === "send" ? spinnerIcon() : icon("send"));
  };

  const draw = () => {
    const wantBar = state === "recording" || state === "transcribing";
    if (composer.classList.contains("is-dictating") !== wantBar) transitionComposer(apply);
    else apply();
  };

  const renderFrame = (nowMs) => {
    if (state !== "recording") return;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width)), height = Math.max(20, Math.floor(rect.height || 22));
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const pxW = Math.floor(width * dpr), pxH = Math.floor(height * dpr);
    if (canvas.width !== pxW || canvas.height !== pxH) { canvas.width = pxW; canvas.height = pxH; }

    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = barColor;
      const barW = 2, slotW = 5, minH = 3, maxH = Math.min(20, height), midY = height / 2;
      const frac = lastSampleMs ? Math.min(1, Math.max(0, (nowMs - lastSampleMs) / METER_MS)) : 0;
      for (let k = 0; ; k++) {
        const minX = width - (k + 0.5 + frac) * slotW;
        if (minX + barW <= 0) break;
        if (minX < width) {
          const idx = levels.length - 1 - k;
          const level = idx >= 0 ? levels[idx] : 0;
          const barH = minH + (maxH - minH) * level;
          ctx.globalAlpha = 0.32 + level * 0.68;
          ctx.beginPath();
          ctx.roundRect(minX, midY - barH / 2, barW, barH, 1);
          ctx.fill();
        }
      }
      ctx.restore();
    }
    rafId = requestAnimationFrame(renderFrame);
  };

  const sampleLevel = () => {
    if (state !== "recording" || !analyser || !analyserBuf) return;
    if (liveContext?.state === "suspended") liveContext.resume().catch(() => {});
    analyser.getFloatTimeDomainData(analyserBuf);
    let sumSq = 0;
    for (let i = 0; i < analyserBuf.length; i++) sumSq += analyserBuf[i] * analyserBuf[i];
    const rms = Math.sqrt(sumSq / Math.max(1, analyserBuf.length));
    levels.push(rms < 0.001 ? 0 : Math.min(1, Math.pow(rms * 7, 0.55)));
    if (levels.length > MAX_LEVELS) levels.splice(0, levels.length - MAX_LEVELS);
    lastSampleMs = performance.now();
  };

  const releaseHardware = () => {
    clearInterval(meterTimer);
    clearTimeout(autoStopTimer);
    cancelAnimationFrame(rafId);
    meterTimer = autoStopTimer = rafId = 0;
    analyser = analyserBuf = null;
    if (muteGain) { quiet(() => muteGain.disconnect()); muteGain = null; }
    if (liveContext) { quiet(() => liveContext.close()); liveContext = null; }
    for (const s of [meterStream, mediaStream]) {
      if (s) for (const track of s.getTracks()) quiet(() => track.stop());
    }
    meterStream = mediaStream = null;
  };

  const encodeWav = (samples, sampleRate) => {
    const buffer = new ArrayBuffer(44 + samples.length * 2), dv = new DataView(buffer);
    const ascii = (off, str) => { for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i)); };
    ascii(0, "RIFF");
    dv.setUint32(4, 36 + samples.length * 2, true);
    ascii(8, "WAVEfmt ");
    dv.setUint32(16, 16, true);
    dv.setUint32(20, 0x00010001, true);
    dv.setUint32(24, sampleRate, true);
    dv.setUint32(28, sampleRate * 2, true);
    dv.setUint32(32, 0x00100002, true);
    ascii(36, "data");
    dv.setUint32(40, samples.length * 2, true);
    for (let i = 0, off = 44; i < samples.length; i++, off += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      dv.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    const bytes = new Uint8Array(buffer), parts = [];
    for (let i = 0; i < bytes.length; i += 0x8000) {
      parts.push(String.fromCharCode(...bytes.subarray(i, i + 0x8000)));
    }
    return btoa(parts.join(""));
  };

  const blobToWavBase64 = async (blob, decodeCtx) => {
    const arrayBuf = blob ? await blob.arrayBuffer().catch(() => new ArrayBuffer(0)) : new ArrayBuffer(0);
    if (!arrayBuf.byteLength || !decodeCtx) {
      quiet(() => decodeCtx?.close());
      return { wav: null, reason: "empty" };
    }
    let decoded;
    try {
      if (decodeCtx.state === "suspended") await decodeCtx.resume().catch(() => {});
      decoded = await decodeCtx.decodeAudioData(arrayBuf.slice(0));
    } catch {
      return { wav: null, reason: "empty" };
    } finally {
      quiet(() => decodeCtx.close());
    }
    if (!decoded || decoded.duration < MIN_DURATION_S) return { wav: null, reason: "short" };

    const channels = decoded.numberOfChannels, len = decoded.length, mono = new Float32Array(len);
    for (let ch = 0; ch < channels; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / channels;
    }
    let peak = 0;
    for (let i = 0; i < len; i++) {
      const v = Math.abs(mono[i]);
      if (v > peak) peak = v;
    }
    if (peak < DEAD_MIC_PEAK) return { wav: null, reason: "dead_mic" };
    if (peak < 0.25) {
      const gain = Math.min(12, 0.5 / peak);
      for (let i = 0; i < len; i++) mono[i] *= gain;
    }

    let resampled = mono, outRate = decoded.sampleRate;
    if (OfflineCtx && outRate !== TARGET_RATE) {
      const offline = new OfflineCtx(1, Math.max(1, Math.ceil(decoded.duration * TARGET_RATE)), TARGET_RATE);
      const buf = offline.createBuffer(1, len, outRate);
      buf.copyToChannel(mono, 0);
      const src = offline.createBufferSource();
      src.buffer = buf;
      src.connect(offline.destination);
      src.start(0);
      resampled = (await offline.startRendering()).getChannelData(0);
      outRate = TARGET_RATE;
    }
    return { wav: encodeWav(resampled, outRate), reason: "ok" };
  };

  const insertTranscript = (rawText, selection) => {
    const clean = String(rawText || "").trim();
    if (!clean) return false;
    const value = input.value;
    const start = Math.min(selection?.start ?? value.length, value.length);
    const end = Math.min(Math.max(start, selection?.end ?? value.length), value.length);
    const lead = start > 0 && !/\s$/.test(value.slice(0, start)) ? " " : "";
    const trail = end < value.length && !/^\s/.test(value.slice(end)) ? " " : "";
    const piece = lead + clean + trail;
    setInput(piece, start + piece.length - trail.length, start, end);
    grow();
    return true;
  };

  const listMicrophones = async (promptIfNeeded = false) => {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    let inputs = (await navigator.mediaDevices.enumerateDevices().catch(() => []))
      .filter((d) => d.kind === "audioinput");
    if (promptIfNeeded && inputs.length && inputs.every((d) => !d.label) && navigator.mediaDevices.getUserMedia) {
      try {
        const temp = await navigator.mediaDevices.getUserMedia({ audio: true });
        for (const t of temp.getTracks()) t.stop();
        inputs = (await navigator.mediaDevices.enumerateDevices().catch(() => []))
          .filter((d) => d.kind === "audioinput");
      } catch {}
    }
    return inputs.map((d, i) => ({ id: d.deviceId, label: d.label || `Microphone ${i + 1}` })).filter((d) => d.id);
  };

  const bindMicrophoneSelect = (select) => {
    const populate = (mics) => {
      select.replaceChildren(new Option("Browser default", ""));
      for (const mic of mics) {
        if (mic.id !== "default") select.append(new Option(mic.label, mic.id));
      }
      if (!mics.length) select.append(new Option("Detect microphones…", "__detect__"));
      const saved = recall(MIC_KEY, "");
      select.value = [...select.options].some((o) => o.value === saved) ? saved : "";
    };
    populate([]);
    listMicrophones(false).then((mics) => { if (select.isConnected) populate(mics); }).catch(() => {});
    select.addEventListener("change", async () => {
      if (select.value === "__detect__") {
        select.value = "";
        const mics = await listMicrophones(true);
        if (select.isConnected) populate(mics);
        return;
      }
      keep(MIC_KEY, select.value);
      toast("Microphone updated");
    });
  };

  const openAudioStream = async () => {
    const base = { echoCancellation: true, noiseSuppression: true, autoGainControl: true };
    const chosenId = recall(MIC_KEY, "");
    if (chosenId) {
      try {
        return await navigator.mediaDevices.getUserMedia({ audio: { ...base, deviceId: { exact: chosenId } } });
      } catch (err) {
        if (err?.name !== "OverconstrainedError" && err?.name !== "NotFoundError") throw err;
      }
    }
    return navigator.mediaDevices.getUserMedia({ audio: base });
  };

  const start = async () => {
    if (state !== "idle") return;
    if (view.overview?.dictation_ready === false) {
      toast("Choose a transcription model in Settings to use voice dictation.");
      void openSettings("defaults");
      return;
    }
    if (!window.isSecureContext && !["localhost", "127.0.0.1", "::1"].includes(location.hostname)) {
      toast("Microphone access requires localhost or HTTPS.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      toast("This browser does not support microphone recording.");
      return;
    }

    savedSelection = {
      start: typeof input.selectionStart === "number" ? input.selectionStart : input.value.length,
      end: typeof input.selectionEnd === "number" ? input.selectionEnd : input.value.length,
    };

    // WebKit suspends AudioContexts created after an await, so unlock synchronously inside the tap gesture.
    const ctx = newAudioCtx();
    const ctl = (active = new AbortController());

    try {
      const stream = await openAudioStream();
      if (ctl.signal.aborted) {
        quiet(() => ctx?.close());
        for (const t of stream.getTracks()) t.stop();
        return;
      }
      mediaStream = stream;
      const firstTrack = stream.getAudioTracks()[0];
      activeMicLabel = firstTrack?.label || "";

      const mime = MIME_CANDIDATES.find((c) => !c || MediaRecorder.isTypeSupported?.(c)) || "";
      const recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
      const chunks = (activeChunks = []);
      recorder.addEventListener("dataavailable", (event) => {
        if (!ctl.signal.aborted && event.data?.size > 0) chunks.push(event.data);
      });
      mediaRecorder = recorder;

      if (ctx) {
        liveContext = ctx;
        if (liveContext.state === "suspended") await liveContext.resume().catch(() => {});
        // Clone and route through a 0-gain sink so Chromium pumps AnalyserNode frames without contending with recorder.
        meterStream = stream.clone ? stream.clone() : stream;
        const source = liveContext.createMediaStreamSource(meterStream);
        analyser = liveContext.createAnalyser();
        analyser.fftSize = 2048;
        analyserBuf = new Float32Array(analyser.fftSize);
        muteGain = liveContext.createGain();
        muteGain.gain.value = 0;
        source.connect(analyser);
        analyser.connect(muteGain);
        muteGain.connect(liveContext.destination);
      }

      firstTrack?.addEventListener("ended", () => {
        if (state === "recording") void finish("insert");
      }, { once: true });

      levels = [];
      lastSampleMs = 0;
      recorder.start();
      state = "recording";
      transcribeIntent = "insert";
      draw();
      barColor = getComputedStyle(voiceBar).color || "#ededef";
      sampleLevel();
      meterTimer = setInterval(sampleLevel, METER_MS);
      rafId = requestAnimationFrame(renderFrame);
      autoStopTimer = setTimeout(() => {
        if (state === "recording") void finish("insert");
      }, MAX_DURATION_S * 1000);
    } catch (err) {
      if (ctx && ctx !== liveContext) quiet(() => ctx.close());
      releaseHardware();
      mediaRecorder = null;
      if (!ctl.signal.aborted) {
        active = null;
        state = "idle";
        draw();
        const denied = ["NotAllowedError", "PermissionDeniedError", "SecurityError"].includes(err?.name);
        toast(denied
          ? "Microphone access is blocked. Allow microphone permission for this site and try again."
          : `Could not start microphone: ${err?.message || "device unavailable"}`);
      }
    }
  };

  const finish = async (intent = "insert") => {
    if (state !== "recording" || !active) return;
    const ctl = active;
    transcribeIntent = intent;
    state = "transcribing";
    draw();

    const decodeCtx = newAudioCtx();
    const micName = activeMicLabel, sel = savedSelection, recorder = mediaRecorder, chunks = activeChunks;
    mediaRecorder = null;
    activeChunks = [];
    const blob = await new Promise((resolve) => {
      const done = () => resolve(new Blob(chunks, { type: recorder?.mimeType || "audio/webm" }));
      if (!recorder || recorder.state === "inactive") { done(); return; }
      recorder.addEventListener("stop", done, { once: true });
      try { recorder.stop(); } catch { done(); }
    });
    releaseHardware();

    if (ctl.signal.aborted) {
      quiet(() => decodeCtx?.close());
      return;
    }

    let shouldSend = false;
    try {
      const { wav: wavBase64, reason } = await blobToWavBase64(blob, decodeCtx);
      if (ctl.signal.aborted) return;
      if (!wavBase64) {
        const who = micName ? ` from "${micName}"` : "";
        toast(reason === "dead_mic"
          ? `No audio signal${who}. Choose another microphone in Settings or check OS microphone permissions.`
          : "Recording was too short.");
        return;
      }
      const res = await api("/api/transcribe", { audio: wavBase64 });
      if (ctl.signal.aborted) return;
      if (!res?.text?.trim()) { toast("No speech detected."); return; }

      let insertedOk = false;
      transitionComposer(() => {
        state = "idle";
        apply();
        insertedOk = insertTranscript(res.text, sel);
      });
      shouldSend = insertedOk && intent === "send";
    } catch (err) {
      if (ctl.signal.aborted) return;
      toast(err?.message || "Voice transcription failed.");
      if (err?.code === "dictation_unconfigured" || err?.code === "dictation_off") void openSettings("defaults");
    } finally {
      if (!ctl.signal.aborted) {
        active = null;
        if (state !== "idle") { state = "idle"; draw(); }
      }
    }
    if (shouldSend && !ctl.signal.aborted && typeof send === "function") await send();
  };

  const cancel = () => {
    if (!active && state === "idle") return false;
    active?.abort();
    active = null;
    const recorder = mediaRecorder;
    mediaRecorder = null;
    activeChunks = [];
    if (recorder && recorder.state !== "inactive") quiet(() => recorder.stop());
    releaseHardware();
    state = "idle";
    draw();
    return true;
  };

  const cleanModelLabel = (m) => String(m || "").replace(/^models\//, "");

  const buildModelSelect = (dict, groups, draft) => {
    const select = el("select");
    select.setAttribute("aria-label", "Transcription model");
    const first = groups.find((g) => g.models?.length);
    const auto = (dict.mode === "auto" && dict.resolved)
      || (first && { connection_name: first.name, model: first.models[0] });
    select.append(new Option(auto ? `Automatic (${auto.connection_name} · ${cleanModelLabel(auto.model)})`
      : "Automatic", "auto"));

    const payloads = new Map();
    for (const g of groups) {
      const og = el("optgroup");
      og.label = g.name;
      for (const m of g.models || []) {
        const key = `model:${g.id}:${m}`;
        payloads.set(key, { connection: g.id, model: m });
        og.append(new Option(cleanModelLabel(m), key));
      }
      og.append(new Option("Custom model…", `custom:${g.id}`));
      select.append(og);
    }

    const saved = dict.saved;
    let selected = "auto";
    if (draft.customConn && groups.some((g) => g.id === draft.customConn)) {
      selected = `custom:${draft.customConn}`;
    } else if (saved?.connection && saved?.model) {
      const group = groups.find((g) => g.id === saved.connection);
      if (!group) {
        select.append(new Option(`${cleanModelLabel(saved.model)} (disconnected)`, "stale"));
        selected = "stale";
      } else {
        selected = (group.models || []).includes(saved.model)
          ? `model:${group.id}:${saved.model}` : `custom:${group.id}`;
      }
    }
    select.value = selected;
    return { select, payloads, selected };
  };

  const buildCustomModelCard = (select, saved, draft, set) => {
    const customInput = el("input", "dictation-custom-input");
    customInput.type = "text";
    customInput.placeholder = "e.g. whisper-1 or faster-whisper-large-v3";
    customInput.value = draft.customConn ? (draft.customText || "")
      : (select.value.startsWith("custom:") ? (saved?.model || "") : "");
    customInput.setAttribute("aria-label", "Custom model ID");
    customInput.addEventListener("input", () => { draft.customText = customInput.value; });

    const saveCustom = async () => {
      if (!select.value.startsWith("custom:")) return;
      const cid = select.value.slice(7), model = customInput.value.trim();
      if (!model || (saved?.connection === cid && saved?.model === model)) return;
      draft.customConn = draft.customText = "";
      if (await set("dictation", { connection: cid, model })) toast("Transcription model saved");
    };
    customInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") { event.preventDefault(); void saveCustom(); }
    });
    customInput.addEventListener("change", () => { void saveCustom(); });

    const customCard = card("Custom model ID", "", customInput);
    customCard.classList.add("dictation-scope", "dictation-custom-scope");
    return { customCard, customInput };
  };

  const renderSettings = (pane, data, draft, { alive, draw: redraw, set, openModels }) => {
    pane.append(el("h3", "", "Voice dictation"));
    const dict = data.dictation || { enabled: true, mode: "auto", connections: [] };
    const groups = Array.isArray(dict.connections) ? dict.connections : [];
    if (!draft.fetched && groups.length) {
      draft.fetched = true;
      api("/api/dictation").then((fresh) => { if (alive() && data) { data.dictation = fresh; redraw(); } })
        .catch(() => {});
    }

    const dictOn = dict.enabled !== false && dict.mode !== "off";
    const detail = groups.length
      ? "Microphone button in the composer. Dictated text is inserted at the cursor."
      : "Connect OpenAI, Groq, Gemini, Mistral, OpenRouter or a custom endpoint in Models to enable dictation.";
    const dictSwitch = toggle(dictOn, async (on) => {
      dictSwitch.setAttribute("aria-checked", String(dictOn));
      dictSwitch.disabled = true;
      try {
        draft.customConn = draft.customText = "";
        await set("dictation", on ? null : { enabled: false });
      } finally {
        dictSwitch.disabled = false;
        if (alive()) pane.querySelector(".dictation-setting .switch")?.focus();
      }
    }, "Voice dictation");
    const dictRow = card("Voice dictation", detail, dictSwitch);
    dictRow.classList.add("dictation-setting");
    pane.append(dictRow);
    if (!dictOn) return;

    if (!groups.length) {
      const connectBtn = el("button", "btn", "Open Models…");
      connectBtn.type = "button";
      connectBtn.addEventListener("click", openModels);
      pane.append(card("Transcription model", "", connectBtn));
      return;
    }

    const { select, payloads, selected } = buildModelSelect(dict, groups, draft);
    const scopeCard = card("Transcription model", "", select);
    scopeCard.classList.add("dictation-scope");
    pane.append(scopeCard);

    const { customCard, customInput } = buildCustomModelCard(select, dict.saved, draft, set);
    if (selected.startsWith("custom:")) pane.append(customCard);

    select.addEventListener("change", async () => {
      const val = select.value;
      if (val.startsWith("custom:")) scopeCard.after(customCard);
      else { customCard.remove(); draft.customConn = draft.customText = ""; }
      if (val === "auto") await set("dictation", null);
      else if (payloads.has(val)) await set("dictation", payloads.get(val));
      else if (val.startsWith("custom:")) {
        draft.customConn = val.slice(7);
        customInput.value = draft.customText = dict.saved?.connection === draft.customConn
          ? (dict.saved.model || "") : "";
        customInput.focus();
      }
    });

    if (navigator.mediaDevices?.enumerateDevices) {
      const micSelect = el("select");
      micSelect.setAttribute("aria-label", "Microphone");
      bindMicrophoneSelect(micSelect);
      const micCard = card("Microphone", "", micSelect);
      micCard.classList.add("dictation-scope", "dictation-mic-scope");
      pane.append(micCard);
    }
  };

  dictateBtn.addEventListener("click", start);
  stopBtn.addEventListener("click", () => { void finish("insert"); });
  sendBtn.addEventListener("click", () => { void finish("send"); });
  cancelBtn.addEventListener("click", () => { cancel(); input.focus(); });
  addEventListener("keydown", (event) => {
    if (event.key === "Escape" && (active || state !== "idle") && !dialog.open) {
      event.preventDefault();
      event.stopPropagation();
      cancel();
      input.focus();
    }
  }, true);
  addEventListener("pagehide", () => { cancel(); });
  addEventListener("freehand-state", draw);

  draw();
  window.freehandDictation = { cancel, sync: draw, renderSettings };
})();
