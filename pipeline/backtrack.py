#!/usr/bin/env python3
"""
Backtrack clip pipeline: turn your own song files into short, vocals-only hook clips.

    songs/<id>.mp3  ──separate──▶  work/vocals/<id>.wav    (Demucs or RoFormer stem split)
                    ──hooks─────▶  work/hooks.json          (where the hook is: start/end seconds)
                    ──cut───────▶  web/clips/<pack>/<id>.m4a + web/clips/manifest.json

Usage:
    python pipeline/backtrack.py import ~/Music/x   # match your audio files to the song list (no renaming)
    python pipeline/backtrack.py status            # what's missing for each catalog song
    python pipeline/backtrack.py separate [--engine demucs|roformer]
    python pipeline/backtrack.py hooks   [--whisper-model large-v3-turbo] [--redo]
    python pipeline/backtrack.py cut
    python pipeline/backtrack.py all               # separate + hooks + cut
    python pipeline/backtrack.py serve             # play the game + fix hooks in the curation page
    python pipeline/backtrack.py pack              # backtrack-songs.zip → open it on your phone in the game

Every step skips songs that are already done, so you can add songs a few at a time.
Restrict any step to some songs with --only id1,id2.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG_DIR = ROOT / "catalog"
SONGS_DIR = ROOT / "songs"
WORK = ROOT / "work"
VOCALS_DIR = WORK / "vocals"
HOOKS_FILE = WORK / "hooks.json"
CLIPS_DIR = ROOT / "web" / "clips"
AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".aiff", ".aif", ".webm"}

PACKS = {
    "demo": {"name": "Warm-up (demo phrases)", "lang": "en"},
    "global": {"name": "Global Hits", "lang": "en"},
    "persian": {"name": "Persian Hits · ترانه‌های ایرانی", "lang": "fa"},
}

# Hook length targets (seconds). Short enough to memorise backwards, long enough to be recognisable.
TARGET_LEN = 3.5
MIN_LEN = 1.5
MAX_LEN = 5.0


# ───────────────────────────── catalog ─────────────────────────────
@dataclass
class Song:
    id: str
    pack: str
    title: str
    artist: str
    start: float | None = None  # manual override from the CSV
    end: float | None = None

    @property
    def source(self) -> Path | None:
        """The user's audio file for this song: songs/<id>.<ext>, in any subfolder."""
        if not SONGS_DIR.exists():
            return None
        for p in SONGS_DIR.rglob(f"{self.id}.*"):
            if p.suffix.lower() in AUDIO_EXTS:
                return p
        return None

    @property
    def vocals(self) -> Path:
        """Vocal stem: mono FLAC (small); older .wav stems still work."""
        wav = VOCALS_DIR / f"{self.id}.wav"
        return wav if wav.exists() else VOCALS_DIR / f"{self.id}.flac"

    @property
    def clip(self) -> Path:
        return CLIPS_DIR / self.pack / f"{self.id}.m4a"


def parse_time(v: str) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    if ":" in v:
        m, s = v.split(":", 1)
        return int(m) * 60 + float(s)
    return float(v)


def load_catalog() -> list[Song]:
    songs: list[Song] = []
    for path in sorted(CATALOG_DIR.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row.get("id"):
                    continue
                songs.append(Song(
                    id=row["id"].strip(),
                    pack=row.get("pack", path.stem).strip() or path.stem,
                    title=row["title"].strip(),
                    artist=row["artist"].strip(),
                    start=parse_time(row.get("start", "")),
                    end=parse_time(row.get("end", "")),
                ))
    ids = [s.id for s in songs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        sys.exit(f"Duplicate ids in catalog: {', '.join(sorted(dupes))}")
    return songs


def select(songs: list[Song], only: str | None) -> list[Song]:
    if not only:
        return songs
    wanted = {x.strip() for x in only.split(",")}
    return [s for s in songs if s.id in wanted]


def load_hooks() -> dict:
    if HOOKS_FILE.exists():
        return json.loads(HOOKS_FILE.read_text(encoding="utf-8"))
    return {}


def save_hooks(hooks: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    HOOKS_FILE.write_text(json.dumps(hooks, indent=2, ensure_ascii=False), encoding="utf-8")


def need(cmd: str, hint: str) -> None:
    if not shutil.which(cmd):
        sys.exit(f"'{cmd}' not found. {hint}")


def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


# ───────────────────────────── 1. separate ─────────────────────────────
def cmd_separate(args) -> None:
    songs = [s for s in select(load_catalog(), args.only) if s.source]
    VOCALS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [s for s in songs if args.redo or not s.vocals.exists()]
    print(f"Separating vocals for {len(todo)} song(s) with {args.engine}…")
    for i, s in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {s.artist} – {s.title}")
        out = WORK / "sep" / s.id
        out.mkdir(parents=True, exist_ok=True)
        if args.engine == "demucs":
            # htdemucs: fast single model. htdemucs_ft (--model htdemucs_ft) is a bit cleaner but ~4x slower.
            # --two-stems keeps only vocals/no_vocals. Uses the Mac GPU (mps) when available.
            dev = []
            try:
                import torch
                if torch.backends.mps.is_available():
                    dev = ["-d", "mps"]
            except ImportError:
                pass
            run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", args.model or "htdemucs", *dev,
                 "-o", out, s.source])
            found = list(out.rglob("vocals.wav"))
        else:
            # audio-separator with a (Mel-)RoFormer vocal model: cleaner vocals than Demucs, especially on reverb.
            need("audio-separator", "pip install 'audio-separator[cpu]'")
            run(["audio-separator", s.source, "--output_dir", out, "--single_stem", "Vocals",
                 "--output_format", "WAV", "-m", args.model or "model_bs_roformer_ep_317_sdr_12.9755.ckpt"])
            found = [p for p in out.rglob("*.wav") if "vocal" in p.name.lower() and "instrumental" not in p.name.lower()]
        if not found:
            print("  ! no vocal stem produced, skipping")
            continue
        # Mono FLAC: ~12 MB per song instead of ~40 MB of stereo WAV, and still exact for cutting.
        dst = VOCALS_DIR / f"{s.id}.flac"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(found[0]), "-ac", "1",
                        "-c:a", "flac", str(dst)], check=True)
        (VOCALS_DIR / f"{s.id}.wav").unlink(missing_ok=True)
        shutil.rmtree(out, ignore_errors=True)
        print(f"  → {s.vocals.relative_to(ROOT)}")


# ───────────────────────────── 2. hooks ─────────────────────────────
_PERSIAN_FIX = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "\u200c": " ", "ـ": ""})


def norm_word(w: str) -> str:
    w = unicodedata.normalize("NFKC", w).translate(_PERSIAN_FIX).lower()
    w = "".join(ch for ch in w if not unicodedata.category(ch).startswith("M"))  # drop diacritics/harakat
    return re.sub(r"[^\w']+", "", w)


def _load_16k(path: Path):
    import numpy as np
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(pcm, dtype=np.float32).copy()


def whisper_backend() -> str | None:
    """mlx-whisper (Apple Silicon GPU) if installed, else faster-whisper, else None."""
    for mod in ("mlx_whisper", "faster_whisper"):
        try:
            __import__(mod)
            return mod
        except ImportError:
            pass
    return None


def transcribe_words(path: Path, lang: str, model_name: str) -> list[tuple[float, float, str]]:
    """Word-level timestamps for the vocal stem. Only the timings are kept; the words are never saved."""
    audio = _load_16k(path)  # decode with ffmpeg ourselves: avoids decoder version clashes in either backend
    words = []
    if whisper_backend() == "mlx_whisper":
        import mlx_whisper
        repo = model_name if "/" in model_name else f"mlx-community/whisper-{model_name}"
        res = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, language=lang, word_timestamps=True,
                                     condition_on_previous_text=False, verbose=None)
        raw = [(w["start"], w["end"], w["word"]) for seg in res.get("segments", []) for w in seg.get("words", [])]
    else:
        from faster_whisper import WhisperModel
        model = transcribe_words._cache.get(model_name)
        if model is None:
            model = WhisperModel(model_name, device="auto", compute_type="auto")
            transcribe_words._cache[model_name] = model
        segments, _ = model.transcribe(audio, language=lang, word_timestamps=True, vad_filter=True,
                                       condition_on_previous_text=False)
        raw = [(w.start, w.end, w.word) for seg in segments for w in (seg.words or [])]
    for start, end, text in raw:
        n = norm_word(text)
        if n:
            words.append((float(start), float(end), n))
    return words


transcribe_words._cache = {}


def hook_from_lyrics(words, rms_at) -> dict | None:
    """The chorus is the line sung most often. Find the most-repeated run of words and use one occurrence."""
    if len(words) < 8:
        return None
    toks = [w[2] for w in words]
    best = None  # (score, n, occurrences)
    for n in range(8, 2, -1):
        seen: dict[tuple, list[int]] = {}
        for i in range(len(toks) - n + 1):
            seen.setdefault(tuple(toks[i:i + n]), []).append(i)
        for gram, idxs in seen.items():
            if len(set(gram)) < max(2, n // 2):  # skip "la la la la", "oh oh oh"
                continue
            occ = []
            for i in idxs:  # keep occurrences that are really separate (≥ 4 s apart)
                if not occ or words[i][0] - words[occ[-1]][0] >= 4.0:
                    occ.append(i)
            if len(occ) < 2:
                continue
            span = words[occ[0] + n - 1][1] - words[occ[0]][0]
            if span > MAX_LEN * 2.5:
                continue
            score = len(occ) * n
            if best is None or score > best[0]:
                best = (score, n, occ)
    if not best:
        return None
    _, n, occ = best
    # Pick the occurrence with the strongest vocals (usually the clearest take, fewer ad-libs over it).
    i0 = max(occ, key=lambda i: rms_at(words[i][0], words[i + n - 1][1]))
    start = words[i0][0]
    # The repeated line itself is the clip. Grow it if it's too short (only across small gaps), trim if too long.
    j = i0 + n - 1
    while (words[j][1] - start < MIN_LEN and j + 1 < len(words)
           and words[j + 1][0] - words[j][1] < 0.6 and words[j + 1][1] - start <= MAX_LEN):
        j += 1
    while words[j][1] - start > MAX_LEN and j > i0:
        j -= 1
    end = words[j][1]
    if end - start < MIN_LEN:
        return None
    return {"start": round(max(0.0, start - 0.08), 2), "end": round(end + 0.2, 2), "method": "lyrics",
            "repeats": len(occ)}


def hook_from_audio(vocals: Path, mix: Path | None) -> dict:
    """No transcript: find the most-repeated stretch of the song (chroma self-similarity) where vocals are loud."""
    import numpy as np
    import librosa

    sr, hop = 22050, 1024
    y_voc, _ = librosa.load(str(vocals), sr=sr, mono=True)
    y_mix = librosa.load(str(mix), sr=sr, mono=True)[0] if mix else y_voc
    fps = sr / hop
    W = int(TARGET_LEN * fps)

    chroma = librosa.feature.chroma_cqt(y=y_mix, sr=sr, hop_length=hop)
    chroma = librosa.feature.stack_memory(chroma, n_steps=4, delay=3)
    X = chroma / (np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9)
    n = X.shape[1]
    rms = librosa.feature.rms(y=y_voc, hop_length=hop)[0][:n]
    rms = np.pad(rms, (0, n - len(rms)))
    act = rms / (np.percentile(rms, 95) + 1e-9)

    S = X.T @ X  # frame-to-frame similarity
    # D[i, j] = how well the W frames starting at i match the W frames starting at j (mean along the diagonal)
    m = n - W
    if m < 4 * W:
        start = float(np.argmax(np.convolve(act, np.ones(W), "valid"))) / fps
        return {"start": round(start, 2), "end": round(start + TARGET_LEN, 2), "method": "loudest"}
    D = np.zeros((m, m), dtype=np.float32)
    for k in range(W):
        D += S[k:k + m, k:k + m]
    D /= W

    rep = np.zeros(m)
    for i in range(m):
        row = D[i].copy()
        row[max(0, i - W):i + W] = -1  # ignore matching itself
        tops = []
        for _ in range(3):  # strongest three separate repeats
            j = int(np.argmax(row))
            tops.append(max(row[j], 0))
            row[max(0, j - W):j + W] = -1
        rep[i] = np.mean(tops)
    voc = np.convolve(act, np.ones(W) / W, "valid")[:m]
    pos = np.linspace(0, 1, m)
    prior = np.clip((pos - 0.05) / 0.1, 0.2, 1) * np.clip((0.97 - pos) / 0.1, 0.2, 1)
    score = rep ** 2 * np.clip(voc, 0, 1.5) * prior
    i = int(np.argmax(score))

    # Snap the start back to the nearest breath (quiet vocal frame) within 1.2 s, so we begin on a phrase,
    # then forward to where the singing actually starts.
    quiet = act < 0.15
    for k in range(i, max(0, i - int(1.2 * fps)), -1):
        if quiet[k]:
            i = k
            break
    while i < n - 1 and quiet[i]:
        i += 1
    start = max(0.0, i / fps - 0.08)
    # End at the first breath after the target length (up to 1.5 s later), so we don't stop mid-word.
    e = int((start + TARGET_LEN) * fps)
    end = start + TARGET_LEN
    for k in range(e, min(n - 1, e + int(1.5 * fps))):
        if quiet[k]:
            end = k / fps + 0.1
            break
    return {"start": round(start, 2), "end": round(min(end, start + MAX_LEN), 2), "method": "audio"}


def make_rms_at(path: Path):
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(str(path), always_2d=True)
    y = y.mean(axis=1)

    def rms_at(a: float, b: float) -> float:
        seg = y[int(a * sr):int(b * sr)]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
    return rms_at


def cmd_hooks(args) -> None:
    hooks = load_hooks()
    songs = select(load_catalog(), args.only)
    have_whisper = whisper_backend() is not None and not args.no_whisper
    if whisper_backend() is None:
        print("No Whisper installed → using audio-only chorus detection (less precise).")
    for s in songs:
        if s.start is not None and s.end is not None:
            hooks[s.id] = {"start": s.start, "end": s.end, "method": "catalog", "locked": True}
            continue
        if not s.vocals.exists():
            continue
        if s.id in hooks and (hooks[s.id].get("locked") or not args.redo):
            continue
        print(f"• {s.artist} – {s.title}")
        h = None
        if have_whisper:
            try:
                words = transcribe_words(s.vocals, PACKS.get(s.pack, {}).get("lang", "en"), args.whisper_model)
                h = hook_from_lyrics(words, make_rms_at(s.vocals))
            except Exception as e:  # keep going on a bad file
                print(f"  ! transcription failed: {e}")
        if h is None:
            h = hook_from_audio(s.vocals, s.source)
        hooks[s.id] = h
        print(f"  → {h['start']:.2f}s – {h['end']:.2f}s  ({h['method']})")
        save_hooks(hooks)  # save as we go
    save_hooks(hooks)


# ───────────────────────────── 3. cut ─────────────────────────────
def cut_clip(s: Song, h: dict) -> float:
    need("ffmpeg", "brew install ffmpeg")
    s.clip.parent.mkdir(parents=True, exist_ok=True)
    start, end = float(h["start"]), float(h["end"])
    dur = end - start
    fade = min(0.06, dur / 4)
    af = ",".join([
        "highpass=f=70",
        "agate=threshold=0.015:ratio=3:attack=5:release=120",  # hush separation leftovers between words
        f"afade=t=in:st=0:d={fade:.3f}",
        f"afade=t=out:st={dur - fade:.3f}:d={fade:.3f}",
        "loudnorm=I=-16:TP=-1.5:LRA=11",
    ])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(s.vocals),
                    "-af", af, "-ac", "1", "-ar", "44100", "-c:a", "aac", "-b:a", "128k", str(s.clip)], check=True)
    return round(dur, 2)


def write_manifest(songs: list[Song], hooks: dict) -> dict:
    packs = []
    for pid, meta in PACKS.items():
        items = []
        for s in songs:
            if s.pack == pid and s.clip.exists() and s.id in hooks:
                h = hooks[s.id]
                items.append({"id": s.id, "title": s.title, "artist": s.artist,
                              "file": f"{s.pack}/{s.id}.m4a", "duration": round(h["end"] - h["start"], 2)})
        packs.append({"id": pid, "name": meta["name"], "lang": meta["lang"], "songs": items})
    manifest = {"packs": packs}
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    (CLIPS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def cmd_cut(args) -> None:
    hooks = load_hooks()
    all_songs = load_catalog()
    for s in select(all_songs, args.only):
        h = hooks.get(s.id)
        if not h or not s.vocals.exists():
            continue
        stale = not s.clip.exists() or s.clip.stat().st_mtime < max(HOOKS_FILE.stat().st_mtime, s.vocals.stat().st_mtime)
        if args.redo or stale:
            cut_clip(s, h)
            print(f"✂ {s.clip.relative_to(ROOT)}")
    m = write_manifest(all_songs, hooks)
    print("Manifest: " + ", ".join(f"{p['name']}: {len(p['songs'])}" for p in m["packs"]))


def _tags(path: Path) -> tuple[str, str]:
    """(artist, title) from the file's tags, falling back to an 'Artist - Title' file name."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=artist,title",
                              "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
        tags = {k.lower(): v for k, v in json.loads(out).get("format", {}).get("tags", {}).items()}
    except Exception:
        tags = {}
    stem = re.sub(r"^\d+[\s.\-_]+", "", path.stem)  # drop track numbers like "03 - "
    fa, ft = (stem.split(" - ", 1) + [""])[:2] if " - " in stem else ("", stem)
    return tags.get("artist") or fa, tags.get("title") or ft


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"\(.*?\)|\[.*?\]|feat\..*|ft\..*|official|audio|video|lyrics?|remaster(ed)?", " ", text)
    return " ".join(re.findall(r"\w+", text))


def cmd_import(args) -> None:
    """Match audio files in a folder to catalog songs and link them into songs/ under the right name."""
    import difflib

    src = Path(args.folder).expanduser()
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        sys.exit(f"No audio files found in {src}")
    catalog = [s for s in load_catalog() if s.pack != "demo"]
    SONGS_DIR.mkdir(exist_ok=True)
    taken = {s.id for s in catalog if s.source}
    linked = {p.resolve() for p in SONGS_DIR.iterdir() if p.is_symlink()}
    unmatched = []
    for f in files:
        if f.resolve() in linked:
            continue  # imported on an earlier run
        artist, title = _tags(f)
        title = re.sub(r"\s*[\(\[][^\)\]]*(official|audio|video|lyric|remaster|hq|hd)[^\)\]]*[\)\]]", "", title, flags=re.I).strip()
        best, score = None, 0.0
        for s in catalog:
            t = difflib.SequenceMatcher(None, _key(title), _key(s.title)).ratio()
            a = difflib.SequenceMatcher(None, _key(artist), _key(s.artist)).ratio() if artist else 0.5
            sc = 0.7 * t + 0.3 * a
            if sc > score:
                best, score = s, sc
        if best and score >= 0.72 and best.id not in taken:
            link = SONGS_DIR / f"{best.id}{f.suffix.lower()}"
            link.unlink(missing_ok=True)
            link.symlink_to(f.resolve())  # a link, not a copy: saves disk space
            taken.add(best.id)
            print(f"  ✓ {f.name}  →  {best.artist} – {best.title}")
        else:
            unmatched.append((f, artist, title))
    if unmatched and args.add_to:
        path = CATALOG_DIR / f"{args.add_to}.csv"
        prefix = "g" if args.add_to == "global" else "p"
        existing = {s.id for s in load_catalog()}
        n = sum(1 for s in load_catalog() if s.pack == args.add_to)
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for f, artist, title in unmatched:
                n += 1
                slug = re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()).strip("-")[:30]
                sid = f"{prefix}{n:03d}-{slug or 'song'}"
                while sid in existing:
                    n += 1
                    sid = f"{prefix}{n:03d}-{slug or 'song'}"
                existing.add(sid)
                w.writerow([sid, args.add_to, title or f.stem, artist or "Unknown", "", ""])
                (SONGS_DIR / f"{sid}{f.suffix.lower()}").symlink_to(f.resolve())
                print(f"  + {f.name}  →  added to {args.add_to} as “{title or f.stem}”")
        unmatched = []
    if unmatched:
        print(f"\n{len(unmatched)} file(s) didn't match a song on the list:")
        for f, artist, title in unmatched:
            print(f"  ? {f.name}   (tags: {artist or '-'} / {title or '-'})")
        print("Re-run with --add-to persian (or global) to add them as new songs.")
    print(f"\nNext: ./bt all   then   ./bt pack")


def cmd_pack(args) -> None:
    """Bundle the song clips into one .zip to open on the phone(s) — keeps them off the public website."""
    import zipfile

    hooks = load_hooks()
    songs = [s for s in load_catalog() if s.pack != "demo"]
    manifest = write_manifest(load_catalog(), hooks)
    manifest["packs"] = [p for p in manifest["packs"] if p["id"] != "demo" and p["songs"]]
    n = sum(len(p["songs"]) for p in manifest["packs"])
    if not n:
        sys.exit("No song clips yet — run `all` (or separate/hooks/cut) first.")
    out = Path(args.out).resolve() if args.out else ROOT / "backtrack-songs.zip"
    by_file = {f"{s.pack}/{s.id}.m4a": s for s in songs}
    # Stored, not compressed: the clips are already AAC, and stored zips are trivial to read in the browser.
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        for p in manifest["packs"]:
            for item in p["songs"]:
                z.write(by_file[item["file"]].clip, item["file"])
    mb = out.stat().st_size / 1e6
    print(f"📦 {out.name}: {n} songs, {mb:.1f} MB")
    print("Send it to each phone (AirDrop → Save to Files, or WhatsApp to yourself → Save),")
    print("then open the game and tap “Load song pack”.")


def cmd_all(args) -> None:
    cmd_separate(args)
    cmd_hooks(args)
    cmd_cut(args)


# ───────────────────────────── status ─────────────────────────────
def cmd_status(args) -> None:
    hooks = load_hooks()
    songs = select(load_catalog(), args.only)
    rows = {"no audio file": [], "needs separate": [], "needs hooks": [], "needs cut": [], "ready": []}
    for s in songs:
        if not s.source and not s.vocals.exists():
            rows["no audio file"].append(s)
        elif not s.vocals.exists():
            rows["needs separate"].append(s)
        elif s.id not in hooks:
            rows["needs hooks"].append(s)
        elif not s.clip.exists():
            rows["needs cut"].append(s)
        else:
            rows["ready"].append(s)
    for k, v in rows.items():
        print(f"{k:>15}: {len(v)}")
    missing = rows["no audio file"]
    if missing and args.verbose:
        print("\nDrop these files into songs/ (any audio format, named exactly like this):")
        for s in missing:
            print(f"  {s.id}.mp3   ← {s.artist} – {s.title}")


# ───────────────────────────── serve (game + curation) ─────────────────────────────
def cmd_serve(args) -> None:
    import http.server
    import socketserver
    from functools import partial

    catalog = {s.id: s for s in load_catalog()}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send_response(302)
                self.send_header("Location", "/web/")
                self.end_headers()
                return
            if self.path == "/api/songs":
                hooks = load_hooks()
                return self._json(200, [
                    {"id": s.id, "pack": s.pack, "title": s.title, "artist": s.artist,
                     "vocals": f"/work/vocals/{s.vocals.name}" if s.vocals.exists() else None,
                     "hook": hooks.get(s.id)} for s in catalog.values() if s.vocals.exists()])
            return super().do_GET()

        def do_POST(self):
            m = re.fullmatch(r"/api/hooks/([\w\-]+)", self.path)
            if not m or m.group(1) not in catalog:
                return self._json(404, {"error": "unknown song"})
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            start, end = float(data["start"]), float(data["end"])
            if not (0 <= start < end) or end - start > 15:
                return self._json(400, {"error": "bad range"})
            s = catalog[m.group(1)]
            hooks = load_hooks()
            hooks[s.id] = {"start": round(start, 2), "end": round(end, 2), "method": "manual", "locked": True}
            save_hooks(hooks)
            cut_clip(s, hooks[s.id])
            write_manifest(list(catalog.values()), hooks)
            return self._json(200, {"ok": True, "hook": hooks[s.id]})

    handler = partial(Handler, directory=str(ROOT))
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Game:      http://localhost:{args.port}/web/")
        print(f"Curation:  http://localhost:{args.port}/web/curate.html")
        httpd.serve_forever()


# ───────────────────────────── CLI ─────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--only", help="comma-separated song ids")
        p.add_argument("--redo", action="store_true", help="redo songs that are already done")
        return p

    p = common(sub.add_parser("status"))
    p.add_argument("-v", "--verbose", action="store_true", help="list songs missing audio files")
    p.set_defaults(fn=cmd_status)
    for name, fn in [("separate", cmd_separate), ("hooks", cmd_hooks), ("cut", cmd_cut), ("all", cmd_all)]:
        p = common(sub.add_parser(name))
        p.add_argument("--engine", choices=["demucs", "roformer"], default="demucs")
        p.add_argument("--model", help="override the separation model name")
        p.add_argument("--whisper-model", default="large-v3-turbo", help="Whisper model (good for English and Persian)")
        p.add_argument("--no-whisper", action="store_true", help="use audio-only chorus detection")
        p.set_defaults(fn=fn)
    p = sub.add_parser("import", help="match a folder of audio files to the song list")
    p.add_argument("folder")
    p.add_argument("--add-to", choices=["global", "persian"], help="add unmatched files to this pack")
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("pack", help="bundle clips into backtrack-songs.zip for phones")
    p.add_argument("--out", help="output path (default: backtrack-songs.zip)")
    p.set_defaults(fn=cmd_pack)
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
