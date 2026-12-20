/* Song packs: a .zip made by `python pipeline/backtrack.py pack`, opened on the phone and kept in IndexedDB.
 * The clips never touch the website itself, so the public site stays code-only.
 */
(function (root) {
  "use strict";

  // ---------- tiny IndexedDB key/value store ----------
  const DB = "backtrack", STORE = "pack";
  function db() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB, 1);
      req.onupgradeneeded = () => req.result.createObjectStore(STORE);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  async function tx(mode, fn) {
    const d = await db();
    return new Promise((resolve, reject) => {
      const t = d.transaction(STORE, mode), s = t.objectStore(STORE);
      const out = fn(s);
      t.oncomplete = () => resolve(out && "result" in out ? out.result : undefined);
      t.onerror = () => reject(t.error);
    });
  }
  const get = (k) => tx("readonly", (s) => s.get(k));

  // ---------- minimal ZIP reader (stored + deflate entries) ----------
  async function readZip(file) {
    const buf = await file.arrayBuffer();
    const v = new DataView(buf);
    let eocd = -1;
    for (let i = buf.byteLength - 22; i >= Math.max(0, buf.byteLength - 66000); i--) {
      if (v.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
    }
    if (eocd < 0) throw new Error("That file isn't a song pack (.zip).");
    const count = v.getUint16(eocd + 10, true);
    let p = v.getUint32(eocd + 16, true);
    const entries = new Map();
    const dec = new TextDecoder();
    for (let n = 0; n < count; n++) {
      if (v.getUint32(p, true) !== 0x02014b50) throw new Error("Damaged song pack.");
      const method = v.getUint16(p + 10, true);
      const csize = v.getUint32(p + 20, true);
      const nlen = v.getUint16(p + 28, true), xlen = v.getUint16(p + 30, true), clen = v.getUint16(p + 32, true);
      const local = v.getUint32(p + 42, true);
      const name = dec.decode(new Uint8Array(buf, p + 46, nlen));
      p += 46 + nlen + xlen + clen;
      if (name.endsWith("/") || name.startsWith("__MACOSX")) continue;
      const start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
      entries.set(name, { method, data: new Uint8Array(buf, start, csize) });
    }
    return entries;
  }
  async function inflate(entry) {
    if (entry.method === 0) return entry.data;
    if (entry.method === 8 && "DecompressionStream" in window) {
      const s = new Blob([entry.data]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
      return new Uint8Array(await new Response(s).arrayBuffer());
    }
    throw new Error("Unsupported compression in song pack — rebuild it with `backtrack.py pack`.");
  }

  /** Import a pack file. Returns its manifest. onProgress(done, total) */
  async function importPack(file, onProgress = () => {}) {
    const entries = await readZip(file);
    const mName = [...entries.keys()].find((k) => k === "manifest.json" || k.endsWith("/manifest.json"));
    if (!mName) throw new Error("No manifest.json in that pack.");
    const base = mName.slice(0, -"manifest.json".length);
    const manifest = JSON.parse(new TextDecoder().decode(await inflate(entries.get(mName))));
    const songs = manifest.packs.flatMap((pk) => pk.songs);
    const clips = [];
    for (const s of songs) {
      const e = entries.get(base + s.file);
      if (!e) continue;
      clips.push([s.file, new Blob([await inflate(e)], { type: "audio/mp4" })]);
    }
    if (!clips.length) throw new Error("That pack has no clips in it.");
    const have = new Set(clips.map((c) => c[0]));
    for (const pk of manifest.packs) pk.songs = pk.songs.filter((s) => have.has(s.file));
    await tx("readwrite", (s) => {
      s.clear();
      clips.forEach(([k, blob], i) => { s.put(blob, "clip:" + k); onProgress(i + 1, clips.length); });
      s.put(manifest, "manifest");
    });
    navigator.storage?.persist?.(); // ask the browser not to evict it
    return manifest;
  }

  const api = {
    importPack,
    manifest: () => get("manifest").catch(() => null),
    clip: (file) => get("clip:" + file),
    clear: () => tx("readwrite", (s) => s.clear()),
  };
  root.BacktrackPack = api;
})(self);
