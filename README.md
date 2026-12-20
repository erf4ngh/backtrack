# Backtrack — the reverse-singing game

Hear a song's hook **vocals only, played backwards**. Sing that gibberish into the mic. Flip your
recording, and it should sound like the original line. Then reveal the song and compare.

```
web/            the game (plain HTML/JS, no build step) + curate.html (hook editor)
pipeline/       backtrack.py: song files → vocal stems → hook timestamps → clips + manifest
catalog/        global.csv, persian.csv (100 songs each), demo.csv (5 text-to-speech phrases)
songs/          ← you put audio files here, named <id>.mp3 (or .m4a/.wav/.flac…)
work/           stems + hooks.json (generated)
```

## Quick start

```bash
python3 pipeline/backtrack.py serve        # open http://localhost:8000/web/
```

The **Warm-up** pack works out of the box. It uses five text-to-speech phrases, so you can try the
whole loop before adding any music.

## Adding the real songs

The tools live in `~/.venvs/backtrack` (install: `python3 -m venv ~/.venvs/backtrack && ~/.venvs/backtrack/bin/pip install -r pipeline/requirements.txt`).
`./bt` runs the pipeline with them.

```bash
./bt import ~/Music/yalda            # match your files to the song list (by tags or "Artist - Title" names)
./bt import ~/Music/yalda --add-to persian   # …and add any that aren't on the list as new songs
./bt all                             # separate vocals → find hooks → cut clips  (~20–40 s per song)
./bt serve                           # check/fix hooks at http://localhost:8000/web/curate.html
./bt pack                            # → backtrack-songs.zip, send it to the phones
```

`import` makes links, not copies, so it costs no disk space. `./bt status -v` lists what's still missing.

### What each step does

| Step | Tool | Notes |
|---|---|---|
| **separate** | [Demucs](https://github.com/facebookresearch/demucs) `htdemucs` | Runs locally on the Mac GPU, about 20–40 s per song. Stems are saved as mono FLAC (~12 MB each). `--model htdemucs_ft` is a little cleaner but ~4× slower. `--engine roformer` uses [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) with a BS-RoFormer model: cleaner vocals, slower. |
| **hooks** | Whisper `large-v3-turbo` word timestamps ([mlx-whisper](https://github.com/ml-explore/mlx-examples) on Apple Silicon, faster-whisper elsewhere) | The chorus is the line sung most often. It finds the most-repeated run of words and uses the loudest occurrence, cut exactly on word boundaries. Handles English and Persian. |
|  | librosa fallback | Without Whisper, it looks for the most-repeated stretch of music (chroma self-similarity) where the vocals are loud, then snaps to breaths. |
| **cut** | ffmpeg | Trims, gates leftover bleed, adds fades, normalises to −16 LUFS, and exports a mono AAC `.m4a` (plays on iPhone and everywhere else). Rewrites `web/clips/manifest.json`. |
| **curate** | `web/curate.html` | Drag a new range on the waveform, preview it forward and reversed, then save. The clip is re-cut on the spot and locked, so later runs won't overwrite it. |

You can also hard-code a hook by filling in `start`/`end` (seconds or `m:ss`) in the catalog CSV.
That always wins.

The game reverses audio in the browser, so only the forward clip is stored.

## How the score works

`web/score.js` compares your flipped take with the original vocal, entirely in the browser:

1. Both are turned into MFCCs: a per-10 ms fingerprint of *which* sound is being made, normalised so
   your voice, mic and volume matter as little as possible.
2. Dynamic time warping lines them up, so being a bit fast or slow is forgiven.
3. **Sounds** compares that alignment against the same take played in the wrong order. Voice and
   mic are identical in both, so they cancel out. What's left is whether the right sounds came in
   the right order. **Rhythm** measures how evenly your timing tracked the original. It can take
   off up to a quarter of the score, but it earns nothing on its own.

Calibrated with `node pipeline/calibrate_score.js`, using macOS voices as stand-ins for different
people: the same line in another voice averages about 60–65 (range 27–97), a different line about
12, singing it forwards 0, noise about 6. Your best score per song is saved, and the ★ total per
pack shows in the top corner.

## Playing on phones (GitHub Pages + a song pack)

The live site is published from `web/` by `.github/workflows/pages.yml` on every push to `main`.
It holds **only the code and the demo phrases**. Song audio is gitignored and never goes on the
public site.

To get the songs onto the phones:

```bash
python pipeline/backtrack.py pack      # → backtrack-songs.zip (all your clips, ~60 KB per song)
```

1. Send `backtrack-songs.zip` to each phone (AirDrop → *Save to Files*, or WhatsApp it to yourself → *Save to Files*).
2. Open the site on the phone and tap **📦 Load song pack**, then pick the zip.
3. It's stored on that phone and works offline. Use *Share → Add to Home Screen* for a full-screen app.

The microphone needs https. GitHub Pages has it, so recording works on phones.
`curate.html` only works locally (`backtrack.py serve`), since it saves to your files.

## ⚠️ Rights: read this before sharing it publicly

The catalogs only list titles and artists. The pipeline uses audio files **you** supply. Making
clips from music you own, for yourself and friends, is the same kind of thing as karaoke apps
that strip vocals locally. **Hosting 200 copyrighted vocal clips on a public site or in the App
Store is different:** each one needs licences (master + publishing). Ways to ship it for real:
- license through a catalog provider (e.g. Lickd, or the labels' direct-licensing programs)
- let players import their own songs, so the pipeline runs on their device or your server
- use original or commissioned recordings, or public-domain/traditional songs (good for some of the Persian classics).

## Ideas for next
- Re-calibrate the score on real backward-sung takes from friends (add them to `calibrate_score.js`).
- Pass-and-play party mode: players take turns, everyone guesses the song from the flipped take.
- Share card: export the flipped take + original as a short video.
- Native iOS wrapper (Capacitor) if you want App Store distribution. The web code carries over as-is.
