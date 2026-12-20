/* Backtrack — reverse-singing game.
 * All audio work happens in the browser with the Web Audio API:
 *   clip (vocals only, forward)  --reverse-->  what the player hears
 *   player's recording           --reverse-->  "flipped" take, should sound like the original
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const STORE_KEY = "backtrack.v1";

  // ---------- persistent state ----------
  const store = loadStore();
  function loadStore() {
    try { return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { return {}; }
  }
  function saveStore() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch {}
  }
  store.played ??= {};   // packId -> [songId]
  store.best ??= {};     // songId -> best score 0..100
  store.settings ??= { listens: 3, countdown: true };

  // ---------- audio plumbing ----------
  let ctx = null;
  function audio() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") ctx.resume();
    return ctx;
  }

  const bufferCache = new Map();
  async function loadBuffer(url) {
    if (bufferCache.has(url)) return bufferCache.get(url);
    let bytes;
    if (url.startsWith("pack:")) { // clip from the imported song pack (IndexedDB)
      const blob = await window.BacktrackPack.clip(url.slice(5));
      if (!blob) throw new Error("This clip is missing — load the song pack again.");
      bytes = await blob.arrayBuffer();
    } else {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Could not load ${url} (${res.status})`);
      bytes = await res.arrayBuffer();
    }
    const buf = await decode(bytes);
    bufferCache.set(url, buf);
    return buf;
  }
  function decode(arrayBuffer) {
    // Promise form isn't available on older Safari; support both.
    return new Promise((resolve, reject) => {
      const p = audio().decodeAudioData(arrayBuffer, resolve, reject);
      if (p && p.then) p.then(resolve, reject);
    });
  }

  function reverseBuffer(buf) {
    const out = audio().createBuffer(buf.numberOfChannels, buf.length, buf.sampleRate);
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const src = buf.getChannelData(c);
      const dst = out.getChannelData(c);
      for (let i = 0, n = src.length; i < n; i++) dst[i] = src[n - 1 - i];
    }
    return out;
  }

  /** Cut leading/trailing silence and normalise loudness, so a flipped take doesn't start with dead air. */
  function tidyTake(buf) {
    const data = buf.getChannelData(0);
    let peak = 0;
    for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]));
    if (peak < 1e-4) return null; // nothing recorded
    const thresh = Math.max(0.02, peak * 0.08);
    const win = Math.floor(buf.sampleRate * 0.01);
    const loud = (i) => { let m = 0; for (let j = i; j < Math.min(i + win, data.length); j++) m = Math.max(m, Math.abs(data[j])); return m > thresh; };
    let start = 0, end = data.length;
    while (start < data.length && !loud(start)) start += win;
    while (end > start && !loud(Math.max(0, end - win))) end -= win;
    const pad = Math.floor(buf.sampleRate * 0.08);
    start = Math.max(0, start - pad);
    end = Math.min(data.length, end + pad);
    const len = Math.max(1, end - start);
    const gain = Math.min(4, 0.9 / peak);
    const out = audio().createBuffer(1, len, buf.sampleRate);
    const dst = out.getChannelData(0);
    for (let i = 0; i < len; i++) dst[i] = data[start + i] * gain;
    // 15 ms fades so the edges don't click
    const f = Math.min(len >> 1, Math.floor(buf.sampleRate * 0.015));
    for (let i = 0; i < f; i++) { dst[i] *= i / f; dst[len - 1 - i] *= i / f; }
    return out;
  }

  let current = null; // { src, raf }
  function stop() {
    if (!current) return;
    try { current.src.onended = null; current.src.stop(); } catch {}
    cancelAnimationFrame(current.raf);
    current.done?.();
    current = null;
  }
  /** Play a buffer, animating a playhead on `canvas` (optional). Resolves when finished or stopped. */
  function play(buf, { rate = 1, canvas = null, color, fwdSpin = false } = {}) {
    stop();
    const ac = audio();
    const src = ac.createBufferSource();
    src.buffer = buf;
    src.playbackRate.value = rate;
    src.connect(ac.destination);
    const t0 = ac.currentTime;
    const dur = buf.duration / rate;
    $("disc").classList.add("spin");
    $("disc").classList.toggle("fwd", fwdSpin);
    return new Promise((resolve) => {
      const entry = { src, raf: 0 };
      entry.done = () => {
        $("disc").classList.remove("spin");
        if (canvas) drawWave(canvas, buf, null, color);
        resolve();
      };
      const tick = () => {
        if (canvas) drawWave(canvas, buf, Math.min(1, (ac.currentTime - t0) / dur), color);
        entry.raf = requestAnimationFrame(tick);
      };
      src.onended = () => { if (current === entry) { cancelAnimationFrame(entry.raf); current = null; entry.done(); } };
      current = entry;
      src.start();
      tick();
    });
  }

  // ---------- waveform drawing ----------
  function drawWave(canvas, buf, progress = null, color = "#ff5c8a") {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
    const g = canvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!buf) return;
    const data = buf.getChannelData(0);
    const bars = Math.floor(w / 3);
    const step = Math.max(1, Math.floor(data.length / bars));
    let peak = 1e-6;
    const peaks = new Float32Array(bars);
    for (let b = 0; b < bars; b++) {
      let m = 0;
      for (let i = b * step; i < Math.min((b + 1) * step, data.length); i++) m = Math.max(m, Math.abs(data[i]));
      peaks[b] = m; peak = Math.max(peak, m);
    }
    for (let b = 0; b < bars; b++) {
      const bh = Math.max(2, (peaks[b] / peak) * (h - 8));
      const played = progress != null && b / bars <= progress;
      g.fillStyle = played ? color : "#4a4166";
      g.fillRect(b * 3, (h - bh) / 2, 2, bh);
    }
  }

  // ---------- recording ----------
  let recorder = null;
  async function startRecording(maxSeconds) {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
    if (store.settings.countdown) await countdown(3);
    const mime = ["audio/webm;codecs=opus", "audio/mp4", "audio/webm", "audio/ogg"]
      .find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported?.(m));
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    const chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const finished = new Promise((resolve) => {
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunks, { type: rec.mimeType || mime || "audio/webm" });
        try { resolve(await decode(await blob.arrayBuffer())); } catch (e) { console.error(e); resolve(null); }
      };
    });
    rec.start();
    const timer = setTimeout(() => rec.state === "recording" && rec.stop(), maxSeconds * 1000);
    recorder = { rec, finished, timer };
    return recorder;
  }
  function stopRecording() {
    if (!recorder) return null;
    clearTimeout(recorder.timer);
    if (recorder.rec.state === "recording") recorder.rec.stop();
    const p = recorder.finished;
    recorder = null;
    return p;
  }

  function countdown(n) {
    const el = $("countdown");
    el.classList.remove("hidden");
    return new Promise((resolve) => {
      const step = () => {
        if (n === 0) { el.classList.add("hidden"); resolve(); return; }
        el.textContent = n--;
        setTimeout(step, 700);
      };
      step();
    });
  }

  // ---------- UI helpers ----------
  function toast(msg, ms = 2600) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.add("hidden"), ms);
  }
  function show(screen) {
    document.querySelectorAll(".screen").forEach((s) => s.classList.toggle("active", s.id === screen));
  }

  // ---------- game ----------
  let manifest = { packs: [] };
  let pack = null;
  let round = null; // { song, fwd, rev, listens, take, takeRev, revealed }

  async function init() {
    try {
      const res = await fetch("clips/manifest.json", { cache: "no-store" });
      manifest = await res.json();
    } catch (e) {
      console.error(e);
    }
    await mergePack();
    $("set-listens").value = String(store.settings.listens);
    $("set-countdown").checked = store.settings.countdown;
    renderPacks();
  }

  /** Songs from an imported pack replace the (empty) built-in packs with the same id. */
  async function mergePack() {
    const pm = await window.BacktrackPack.manifest();
    manifest.packs = (manifest.packs || []).filter((p) => !p.fromPack);
    if (pm) {
      for (const p of pm.packs) {
        if (!p.songs.length) continue;
        const songs = p.songs.map((s) => ({ ...s, src: `pack:${s.file}` }));
        const i = manifest.packs.findIndex((x) => x.id === p.id);
        const entry = { ...p, songs, fromPack: true };
        if (i >= 0) manifest.packs[i] = entry; else manifest.packs.push(entry);
      }
    }
    const n = pm ? pm.packs.reduce((a, p) => a + p.songs.length, 0) : 0;
    $("pack-status").textContent = n ? `Song pack loaded: ${n} songs on this device.` : "No song pack on this device yet.";
    $("remove-pack").classList.toggle("hidden", !n);
  }

  function renderPacks() {
    const el = $("packs");
    el.innerHTML = "";
    for (const p of manifest.packs) {
      const played = (store.played[p.id] || []).filter((id) => p.songs.some((s) => s.id === id)).length;
      const b = document.createElement("button");
      b.className = "pack";
      b.disabled = p.songs.length === 0;
      b.innerHTML = `<h2></h2><p></p><div class="bar"><i></i></div>`;
      b.querySelector("h2").textContent = p.name;
      const bests = p.songs.map((s) => store.best[s.id]).filter((v) => v != null);
      const avg = bests.length ? ` · avg ${Math.round(bests.reduce((a, b) => a + b, 0) / bests.length)}` : "";
      b.querySelector("p").textContent = p.songs.length
        ? `${p.songs.length} songs · ${played} played${avg}`
        : "No songs yet — tap “Load song pack” below";
      b.querySelector("i").style.width = p.songs.length ? `${(100 * played) / p.songs.length}%` : "0";
      b.onclick = () => { audio(); startPack(p); };
      el.appendChild(b);
    }
  }

  function startPack(p) {
    pack = p;
    $("pack-name").textContent = p.name;
    show("screen-round");
    nextRound();
  }

  function pickSong() {
    const played = new Set(store.played[pack.id] || []);
    let pool = pack.songs.filter((s) => !played.has(s.id));
    if (pool.length === 0) {
      toast("You've played every song in this pack — starting over!");
      store.played[pack.id] = [];
      saveStore();
      pool = pack.songs.slice();
    }
    return pool[Math.floor(Math.random() * pool.length)];
  }

  async function nextRound() {
    stop();
    if (recorder) await stopRecording();
    const song = pickSong();
    round = { song, fwd: null, rev: null, listens: 0, take: null, takeRev: null, revealed: false,
              score: null, scoring: null, flipped: false };
    const playedCount = (store.played[pack.id] || []).length;
    $("round-num").textContent = `Song ${playedCount + 1} of ${pack.songs.length}`;
    updateChip();
    $("song-title").textContent = song.title;
    $("song-artist").textContent = song.artist;
    for (const id of ["song-title", "song-artist"]) {
      $(id).classList.add("hidden");
      $(id).setAttribute("dir", "auto");
    }
    $("disc").querySelector(".disc-inner").textContent = "?";
    $("btn-original").classList.add("hidden");
    $("score-panel").classList.add("hidden");
    $("btn-take").disabled = true;
    $("btn-flip").disabled = true;
    $("btn-reveal").disabled = true;
    $("btn-record").textContent = "● Record";
    $("btn-record").classList.remove("on");
    $("step-record").classList.add("locked");
    $("step-flip").classList.add("locked");
    drawWave($("wave-take"), null);
    updateListens();

    try {
      round.fwd = await loadBuffer(song.src || `clips/${song.file}`);
      round.rev = reverseBuffer(round.fwd);
      drawWave($("wave-clip"), round.rev);
    } catch (e) {
      console.error(e);
      toast(e.message);
    }
  }

  function updateChip() {
    const total = pack.songs.reduce((a, s) => a + (store.best[s.id] || 0), 0);
    $("score-chip").textContent = `★ ${total}`;
  }

  /** Score the current take in the background; the result is shown once the player has heard it flipped. */
  function scoreTake() {
    const r = round, take = r.takeRev;
    r.score = null;
    r.scoring = window.BacktrackScore.scoreBuffers(r.fwd, take).then((res) => {
      if (round !== r || r.takeRev !== take) return; // a newer take replaced this one
      r.score = res;
      const prev = store.best[r.song.id];
      r.newBest = prev == null || res.score > prev;
      if (r.newBest) { store.best[r.song.id] = res.score; saveStore(); updateChip(); }
      if (r.flipped || r.revealed) showScore();
    }).catch((e) => { console.error(e); });
  }

  function showScore() {
    const panel = $("score-panel");
    panel.classList.remove("hidden");
    const res = round.score;
    if (!res) {
      $("score-num").textContent = "…"; $("score-verdict").textContent = "Scoring…";
      $("score-sounds").textContent = $("score-rhythm").textContent = "–"; $("score-best").textContent = "";
      return;
    }
    if (panel.dataset.shown === `${round.song.id}:${res.score}:${round.takeId}`) return;
    panel.dataset.shown = `${round.song.id}:${res.score}:${round.takeId}`;
    panel.classList.remove("pop"); void panel.offsetWidth; panel.classList.add("pop");
    $("score-verdict").textContent = res.reason === "silent" ? "Didn't hear any singing." : window.BacktrackScore.verdict(res.score);
    $("score-sounds").textContent = res.sounds;
    $("score-rhythm").textContent = res.rhythm;
    $("score-best").textContent = round.newBest ? "🏆 New best!" : `Best ${store.best[round.song.id]}`;
    const t0 = performance.now(), el = $("score-num");
    const tick = (t) => {
      const k = Math.min(1, (t - t0) / 700);
      el.textContent = Math.round(res.score * (1 - (1 - k) ** 3));
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  function updateListens() {
    const max = store.settings.listens;
    const left = max - round.listens;
    $("listens-left").textContent = max >= 99 ? "Unlimited listens" : `${left} listen${left === 1 ? "" : "s"} left`;
    $("btn-listen").disabled = left <= 0 && !round.revealed;
  }

  // ---------- wiring ----------
  $("btn-listen").onclick = async () => {
    if (!round?.rev) return;
    round.listens++;
    updateListens();
    $("step-record").classList.remove("locked");
    const slow = $("btn-slow").getAttribute("aria-pressed") === "true";
    await play(round.rev, { rate: slow ? 0.75 : 1, canvas: $("wave-clip") });
  };

  $("btn-slow").onclick = (e) => {
    const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(on));
  };

  $("btn-record").onclick = async () => {
    const btn = $("btn-record");
    if (recorder) {
      btn.textContent = "Processing…";
      const raw = await stopRecording();
      return finishTake(raw);
    }
    stop();
    btn.disabled = true;
    try {
      const max = Math.max(6, (round.fwd?.duration || 4) * 2 + 2);
      const r = await startRecording(max);
      btn.textContent = "■ Stop";
      btn.classList.add("on");
      // auto-stop path
      r.finished.then((raw) => { if (recorder === r) { recorder = null; finishTake(raw); } });
    } catch (e) {
      console.error(e);
      toast("Microphone unavailable — allow mic access (and use https or localhost).", 5000);
    } finally {
      btn.disabled = false;
    }
  };

  function finishTake(raw) {
    const btn = $("btn-record");
    btn.classList.remove("on");
    btn.textContent = "● Re-record";
    const take = raw && tidyTake(raw);
    if (!take) { toast("Didn't catch anything — try again a bit louder."); return; }
    round.take = take;
    round.takeRev = reverseBuffer(take);
    round.takeId = (round.takeId || 0) + 1;
    round.flipped = false;
    $("score-panel").classList.add("hidden");
    scoreTake();
    drawWave($("wave-take"), take, null, "#5ce1ff");
    $("btn-take").disabled = false;
    $("btn-flip").disabled = false;
    $("btn-reveal").disabled = false;
    $("step-flip").classList.remove("locked");
  }

  $("btn-take").onclick = () => round?.take && play(round.take, { canvas: $("wave-take"), color: "#5ce1ff" });
  $("btn-flip").onclick = async () => {
    if (!round?.takeRev) return;
    const r = round;
    await play(r.takeRev, { fwdSpin: true });
    if (round === r) { r.flipped = true; showScore(); }
  };

  $("btn-reveal").onclick = () => {
    round.revealed = true;
    $("song-title").classList.remove("hidden");
    $("song-artist").classList.remove("hidden");
    $("disc").querySelector(".disc-inner").textContent = "♪";
    $("btn-original").classList.remove("hidden");
    if (round.takeRev) showScore();
    updateListens();
  };
  $("btn-original").onclick = () => round?.fwd && play(round.fwd, { fwdSpin: true });

  $("btn-next").onclick = () => {
    if (round) {
      const list = (store.played[pack.id] ||= []);
      if (!list.includes(round.song.id)) list.push(round.song.id);
      saveStore();
    }
    nextRound();
  };

  $("back-home").onclick = async () => {
    stop();
    if (recorder) await stopRecording();
    renderPacks();
    show("screen-home");
  };

  $("set-listens").onchange = (e) => { store.settings.listens = Number(e.target.value); saveStore(); };
  $("set-countdown").onchange = (e) => { store.settings.countdown = e.target.checked; saveStore(); };
  $("load-pack").onclick = () => $("pack-file").click();
  $("pack-file").onchange = async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const btn = $("load-pack");
    btn.disabled = true;
    try {
      await window.BacktrackPack.importPack(file, (d, t) => { btn.textContent = `Saving ${d}/${t}…`; });
      bufferCache.clear();
      await mergePack();
      renderPacks();
      toast("Song pack loaded — have fun! 🍉", 3500);
    } catch (err) {
      console.error(err);
      toast(err.message || "Couldn't read that file.", 5000);
    } finally {
      btn.disabled = false;
      btn.textContent = "📦 Load song pack";
    }
  };
  $("remove-pack").onclick = async () => {
    if (!confirm("Remove the song pack from this device?")) return;
    await window.BacktrackPack.clear();
    bufferCache.clear();
    await mergePack();
    renderPacks();
  };
  $("reset-progress").onclick = () => { store.played = {}; saveStore(); renderPacks(); toast("Progress reset"); };

  window.addEventListener("resize", () => {
    if (round?.rev) drawWave($("wave-clip"), round.rev);
    if (round?.take) drawWave($("wave-take"), round.take, null, "#5ce1ff");
  });

  if ("serviceWorker" in navigator && location.protocol !== "file:") {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }

  init();
})();
