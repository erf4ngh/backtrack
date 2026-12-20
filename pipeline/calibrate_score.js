#!/usr/bin/env node
/* Calibrate web/score.js on macOS text-to-speech voices.
 *   node pipeline/calibrate_score.js <tmpdir>
 * A "reference" voice says each phrase; other voices saying the same phrase stand in for a good imitation;
 * other phrases, reversed audio and noise stand in for bad takes. Prints distances and final scores.
 */
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");
const S = require("../web/score.js");

const dir = process.argv[2] || fs.mkdtempSync("/tmp/bt-cal-");
fs.mkdirSync(dir, { recursive: true });
const PHRASES = [
  "Hello there, how are you today?",
  "Backwards singing is harder than it looks",
  "Pizza for breakfast every single day",
  "I left my keys inside the car again",
  "Never trust a cat with a secret",
];
const REF = "Samantha";
const OTHERS = ["Daniel", "Fred", "Albert", "Flo (English (US))", "Eddy (English (US))", "Grandpa (English (US))"];

function pcm(voice, text, rate = 165) {
  const key = `${voice}-${rate}-${text}`.replace(/[^a-z0-9]+/gi, "_");
  const aiff = path.join(dir, key + ".aiff");
  if (!fs.existsSync(aiff)) execFileSync("say", ["-v", voice, "-r", String(rate), "-o", aiff, text]);
  const raw = execFileSync("ffmpeg", ["-nostdin", "-v", "error", "-i", aiff, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
    { maxBuffer: 1 << 26 });
  return new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
}
const rev = (x) => Float32Array.from(x).reverse();
const noise = (n) => Float32Array.from({ length: n }, () => (Math.random() * 2 - 1) * 0.2);

const groups = {};
const add = (g, r) => (groups[g] ||= []).push(r);
PHRASES.forEach((p, k) => {
  const ref = pcm(REF, p);
  for (const v of OTHERS) add("same line, other voice", S.compare(ref, pcm(v, p)));
  add("same line, slow (120)", S.compare(ref, pcm("Daniel", p, 120)));
  add("same line, fast (230)", S.compare(ref, pcm("Daniel", p, 230)));
  for (const v of ["Daniel", "Fred"]) add("different line", S.compare(ref, pcm(v, PHRASES[(k + 1) % PHRASES.length])));
  add("different line", S.compare(ref, pcm(REF, PHRASES[(k + 2) % PHRASES.length])));
  add("sang it forwards (flip = reversed)", S.compare(ref, rev(pcm("Daniel", p))));
  add("noise", S.compare(ref, noise(ref.length)));
});

const f = (x) => (x == null ? "  -  " : x.toFixed(2).padStart(5));
for (const [g, rs] of Object.entries(groups)) {
  const d = rs.map((r) => r.dist).filter((x) => x != null);
  const q = rs.map((r) => r.ratio).filter((x) => x != null);
  const w = rs.map((r) => r.warp).filter((x) => x != null);
  const sc = rs.map((r) => r.score);
  console.log(`${g.padEnd(36)} dist ${f(Math.min(...d))}–${f(Math.max(...d))}  ratio ${f(Math.min(...q))}–${f(Math.max(...q))} warp ${f(Math.min(...w))}–${f(Math.max(...w))}  score ${String(Math.min(...sc)).padStart(3)}–${String(Math.max(...sc)).padStart(3)}  avg ${Math.round(sc.reduce((a, b) => a + b, 0) / sc.length)}`);
}
