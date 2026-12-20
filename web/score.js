/* Backtrack scoring: how close is the flipped take to the original vocal?
 *
 *  1. Both signals → 16 kHz mono → MFCCs (a compact "what sound is being made" fingerprint per 10 ms),
 *     normalised per recording, so a different voice, mic or loudness doesn't matter much.
 *  2. Dynamic time warping lines the two up, so singing a bit faster or slower is forgiven.
 *  3. Sounds score = how well the aligned frames match.
 *     Rhythm score = how evenly the timing matches (no big stretches or rushes) and similar overall length.
 *
 * Runs in the browser (window.BacktrackScore) and in Node (require) for calibration.
 */
(function (root) {
  "use strict";

  const SR = 16000, FRAME = 400, HOP = 160, NFFT = 512, NMEL = 26, NCEP = 13;

  // Calibration (pipeline/calibrate_score.js), on the ratio  dist(original, take) / dist(original, take reversed).
  // Other voices saying the same line: 0.32–0.87 (median 0.72). A different line: 0.90+ (median 1.0).
  // The flipped take of someone who sang it forwards: 1.15+.
  const CAL = { good: 0.62, bad: 0.97 };

  // ---------- DSP helpers ----------
  const hamming = new Float32Array(FRAME).map((_, i) => 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (FRAME - 1)));

  function fft(re, im) { // in-place radix-2
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
        }
      }
    }
  }

  const melFilters = (() => {
    const hz2mel = (h) => 2595 * Math.log10(1 + h / 700), mel2hz = (m) => 700 * (10 ** (m / 2595) - 1);
    const lo = hz2mel(80), hi = hz2mel(7600);
    const pts = Array.from({ length: NMEL + 2 }, (_, i) => Math.floor(((NFFT + 1) * mel2hz(lo + ((hi - lo) * i) / (NMEL + 1))) / SR));
    return Array.from({ length: NMEL }, (_, m) => {
      const f = new Float32Array(NFFT / 2 + 1);
      for (let k = pts[m]; k < pts[m + 1]; k++) f[k] = (k - pts[m]) / Math.max(1, pts[m + 1] - pts[m]);
      for (let k = pts[m + 1]; k < pts[m + 2]; k++) f[k] = (pts[m + 2] - k) / Math.max(1, pts[m + 2] - pts[m + 1]);
      return f;
    });
  })();

  const dct = Array.from({ length: NCEP }, (_, c) => new Float32Array(NMEL).map((_, m) => Math.cos((Math.PI * c * (m + 0.5)) / NMEL)));

  /** pcm: Float32Array at 16 kHz → { frames: Float32Array[] (12-dim, normalised), energy: Float32Array } */
  function features(pcm) {
    // pre-emphasis
    const x = new Float32Array(pcm.length);
    for (let i = 1; i < pcm.length; i++) x[i] = pcm[i] - 0.97 * pcm[i - 1];
    const n = Math.max(0, Math.floor((x.length - FRAME) / HOP) + 1);
    const ceps = [], energy = new Float32Array(n);
    const re = new Float32Array(NFFT), im = new Float32Array(NFFT), mel = new Float32Array(NMEL);
    for (let t = 0; t < n; t++) {
      re.fill(0); im.fill(0);
      let e = 0;
      for (let i = 0; i < FRAME; i++) { const v = x[t * HOP + i]; re[i] = v * hamming[i]; e += v * v; }
      energy[t] = 10 * Math.log10(e / FRAME + 1e-10);
      fft(re, im);
      for (let m = 0; m < NMEL; m++) {
        let s = 0; const f = melFilters[m];
        for (let k = 0; k <= NFFT / 2; k++) if (f[k]) s += f[k] * (re[k] * re[k] + im[k] * im[k]);
        mel[m] = Math.log(s + 1e-8);
      }
      const c = new Float32Array(NCEP - 1); // drop c0 (loudness)
      for (let k = 1; k < NCEP; k++) { let s = 0; for (let m = 0; m < NMEL; m++) s += dct[k][m] * mel[m]; c[k - 1] = s; }
      ceps.push(c);
    }
    // keep only the voiced part: trim frames more than 35 dB below the peak at both ends
    let peak = -Infinity; for (const e of energy) peak = Math.max(peak, e);
    let a = 0, b = n - 1;
    while (a < b && energy[a] < peak - 35) a++;
    while (b > a && energy[b] < peak - 35) b--;
    const frames = ceps.slice(a, b + 1), en = energy.slice(a, b + 1);
    // cepstral mean & variance normalisation (voice/mic independence)
    const D = NCEP - 1, mu = new Float32Array(D), sd = new Float32Array(D);
    for (const f of frames) for (let d = 0; d < D; d++) mu[d] += f[d] / frames.length;
    for (const f of frames) for (let d = 0; d < D; d++) sd[d] += (f[d] - mu[d]) ** 2 / frames.length;
    for (const f of frames) for (let d = 0; d < D; d++) f[d] = (f[d] - mu[d]) / (Math.sqrt(sd[d]) + 1e-6);
    // Keep the 8 lowest coefficients (the vowel/consonant shape; higher ones mostly describe the voice itself)
    // and add how fast each is changing (deltas). This separated right vs wrong lines best in calibration.
    const K = 8, out = frames.map((f, i) => {
      const a = frames[Math.max(0, i - 2)], b = frames[Math.min(frames.length - 1, i + 2)];
      const o = new Float32Array(2 * K);
      for (let k = 0; k < K; k++) { o[k] = f[k]; o[K + k] = (b[k] - a[k]) / 4; }
      return o;
    });
    return { frames: out, energy: en, peak };
  }

  /** DTW with a band so absurd alignments (e.g. the line sung in the wrong order) can't sneak through. */
  function dtw(A, B) {
    const n = A.length, m = B.length, BAND = 0.3;
    const INF = 1e30, D = new Float64Array((n + 1) * (m + 1)).fill(INF), L = new Uint32Array((n + 1) * (m + 1));
    const dir = new Uint8Array((n + 1) * (m + 1));
    const idx = (i, j) => i * (m + 1) + j;
    D[0] = 0;
    for (let i = 1; i <= n; i++) {
      for (let j = 1; j <= m; j++) {
        if (Math.abs(i / n - j / m) > BAND) continue;
        let dot = 0, na = 0, nb = 0; const a = A[i - 1], b = B[j - 1];
        for (let k = 0; k < a.length; k++) { dot += a[k] * b[k]; na += a[k] * a[k]; nb += b[k] * b[k]; }
        const d = 1 - dot / (Math.sqrt(na * nb) + 1e-9);
        let best = D[idx(i - 1, j - 1)], s = 0;
        if (D[idx(i - 1, j)] < best) { best = D[idx(i - 1, j)]; s = 1; }
        if (D[idx(i, j - 1)] < best) { best = D[idx(i, j - 1)]; s = 2; }
        if (best >= INF) continue;
        D[idx(i, j)] = best + d;
        L[idx(i, j)] = L[[idx(i - 1, j - 1), idx(i - 1, j), idx(i, j - 1)][s]] + 1;
        dir[idx(i, j)] = s;
      }
    }
    const total = D[idx(n, m)];
    if (total >= INF) return null;
    // walk back the path to measure how uneven the timing was
    let i = n, j = m, dev = 0, steps = 0;
    while (i > 0 && j > 0) {
      dev += Math.abs(i / n - j / m); steps++;
      const s = dir[idx(i, j)];
      if (s === 0) { i--; j--; } else if (s === 1) i--; else j--;
    }
    return { dist: total / L[idx(n, m)], warp: dev / steps };
  }

  const clamp01 = (v) => Math.max(0, Math.min(1, v));

  /** original, take: Float32Array @16 kHz. take should already be flipped back to forward. */
  function compare(original, take) {
    const A = features(original), B = features(take);
    if (B.frames.length < 20 || B.peak < -50) return { score: 0, sounds: 0, rhythm: 0, reason: "silent" };
    const r = dtw(A.frames, B.frames);
    if (!r) return { score: 0, sounds: 0, rhythm: 0, reason: "nomatch" };
    // Baseline: the same take played in the wrong order. Same voice, same mic, same vowels — only the order differs,
    // so the ratio cancels out who is singing and measures whether the right sounds came in the right order.
    const rb = dtw(A.frames, B.frames.slice().reverse());
    r.ratio = rb ? r.dist / rb.dist : 0.5;
    const sounds = 100 * clamp01((CAL.bad - r.ratio) / (CAL.bad - CAL.good));
    const lenRatio = Math.min(A.frames.length, B.frames.length) / Math.max(A.frames.length, B.frames.length);
    const rhythm = 100 * clamp01(1 - r.warp / 0.12) * clamp01((lenRatio - 0.35) / 0.4);
    // Rhythm can only take away up to a quarter: right sounds in the wrong timing still mostly counts,
    // but good timing with the wrong sounds (or noise) earns nothing.
    const score = Math.round(sounds * (0.75 + 0.25 * rhythm / 100));
    return { score, sounds: Math.round(sounds), rhythm: Math.round(rhythm), dist: r.dist, ratio: r.ratio, warp: r.warp, lenRatio };
  }

  /** Browser helper: resample an AudioBuffer to 16 kHz mono Float32Array. */
  async function toPcm16k(buffer) {
    const len = Math.ceil(buffer.duration * SR);
    const off = new OfflineAudioContext(1, len, SR);
    const src = off.createBufferSource();
    src.buffer = buffer; src.connect(off.destination); src.start();
    return (await off.startRendering()).getChannelData(0);
  }

  async function scoreBuffers(originalBuf, flippedTakeBuf) {
    return compare(await toPcm16k(originalBuf), await toPcm16k(flippedTakeBuf));
  }

  function verdict(s) {
    if (s >= 90) return "Uncanny. Are you a tape machine?";
    if (s >= 75) return "Wow — that's really the song!";
    if (s >= 60) return "Recognisable! Nice ear.";
    if (s >= 40) return "Getting there…";
    if (s >= 20) return "Hmm, a different song maybe?";
    return "That's… gibberish squared.";
  }

  const api = { features, dtw, compare, scoreBuffers, toPcm16k, verdict, CAL };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BacktrackScore = api;
})(typeof self !== "undefined" ? self : this);
