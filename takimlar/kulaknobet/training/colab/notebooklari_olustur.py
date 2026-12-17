#!/usr/bin/env python3
"""Generate the Colab notebooks in this folder from plain Python cell lists.

Notebooks are generated (not hand-edited) so they stay reviewable in git.
Run:  python training/colab/notebooklari_olustur.py
"""
from __future__ import annotations

import json
from pathlib import Path

BURASI = Path(__file__).resolve().parent


def nb(hucreler: list[tuple[str, str]]) -> dict:
    cells = []
    for tur, kaynak in hucreler:
        kaynak = kaynak.strip("\n") + "\n"
        satirlar = kaynak.splitlines(keepends=True)
        if tur == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": satirlar})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": satirlar})
    return {
        "cells": cells,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ----------------------------------------------------------------------------- shared snippets

MOUNT = r'''
from google.colab import drive
drive.mount('/content/drive')
import os, pathlib
DRIVE = pathlib.Path('/content/drive/MyDrive/kulaknobet')
DRIVE.mkdir(parents=True, exist_ok=True)
print('Drive ready:', DRIVE)
'''

RESAMPLE_HELPERS = r'''
import io, wave, numpy as np
from math import gcd
from scipy.signal import resample_poly

def read_wav_bytes(b):
    """Read PCM/float WAV bytes -> (float32 array [n, ch], sr). Uses scipy (Colab side only)."""
    from scipy.io import wavfile
    sr, x = wavfile.read(io.BytesIO(b))
    if x.dtype == np.int16:   x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32: x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8: x = (x.astype(np.float32) - 128.0) / 128.0
    else:                     x = x.astype(np.float32)
    if x.ndim == 1: x = x[:, None]
    return x, sr

def to_16k(x, sr):
    """Mono float32 -> 16 kHz float32 with scipy.signal.resample_poly (same filter as src/ozellik.py)."""
    if sr == 16000: return x.astype(np.float32)
    g = gcd(16000, sr)
    return resample_poly(x.astype(np.float64), 16000 // g, sr // g).astype(np.float32)

def write_wav16(path, x, sr=16000):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    y = np.clip(np.round(x * 32767.0), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(y.tobytes())
'''

PROGRESS = r'''
# Progress bookkeeping on Drive: every finished step is recorded, so a disconnect never loses finished work.
import json, time
def progress_load(out):
    p = out / '_progress.json'
    return json.loads(p.read_text()) if p.exists() else {}
def progress_mark(out, step, **info):
    out.mkdir(parents=True, exist_ok=True)
    d = progress_load(out); d[step] = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), **info}
    tmp = out / '_progress.json.tmp'; tmp.write_text(json.dumps(d, indent=1)); tmp.replace(out / '_progress.json')
def save_csv(df, path):
    tmp = path.with_suffix('.tmp'); df.to_csv(tmp, index=False); tmp.replace(path)
def aria2(url, folder, name):
    # Zenodo throttles single connections (~0.7 MB/s on Colab, 16 Dec 2026); aria2c with 8 connections gave 8-16 MB/s.
    import subprocess, shutil
    if not shutil.which('aria2c'):
        subprocess.run('apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y aria2 > /dev/null 2>&1', shell=True)
    subprocess.run(['aria2c', '-c', '-x', '8', '-s', '8', '-k', '64M', '--file-allocation=none', '--max-tries=50',
                    '--retry-wait=10', '--summary-interval=60', '--console-log-level=warn', '-d', str(folder), '-o', name, url],
                   check=True)
'''

RESUME_MD = r'''
**Resume rule:** if the next cell prints `ALREADY COMPLETE`, skip straight to the last cell (**Summary**). Otherwise just
*Run all* again after a disconnect: finished WAVs are skipped, the saved split is reused, the manifest is rebuilt.
The raw archive lives on the VM disk; after a full VM reset it is downloaded again (`aria2c -c` resumes partial files).
'''

# ----------------------------------------------------------------------------- 01 DJI Flip

DJI = [
    ("md", r'''
# 01 — DJI Flip 16-channel dataset → compact 16 kHz mono WAVs on Drive

Source: Wang, Chen, Chen, Liu (2026), *A 16-Channel Acoustic Dataset for Passive Ground-Based Monitoring of Small Drones*, v1.1.0,
Zenodo DOI 10.5281/zenodo.23613504, **CC BY 4.0**. 273 recordings × 16 channels (48 kHz/16-bit).

What this notebook does
1. Downloads the base archive (20.4 GB) + the 9 Nov 2026 maintenance patch to the Colab VM disk (not Drive) and verifies SHA-256.
2. **Inspects** the archive and `dataset/metadata/` (the file naming is not documented on the record page).
3. Keeps `CHANNELS` (default 2) per recording, reads them **directly from the zip** (no full extraction), resamples to 16 kHz mono.
4. Splits **by recording group** (all channels of a recording in one split; loudspeaker replays of FSD50K clips are train-only).
5. Writes WAVs + `manifest.csv` to `MyDrive/kulaknobet/data/dji_flip/`, deletes the raw archive, prints sizes/counts.

Runtime: Colab Pro, standard CPU runtime is enough. Download ≈ 20–40 min. **Run the inspection cells first and read their output.**
'''),
    ("code", MOUNT),
    ("code", PROGRESS),
    ("md", RESUME_MD),
    ("code", r'''
OUT = DRIVE / 'data' / 'dji_flip'
prog = progress_load(OUT)
print(json.dumps(prog, indent=1) if prog else 'no previous progress')
print('ALREADY COMPLETE -> run only the Summary cell' if 'done' in prog else 'not complete -> run all cells')
'''),
    ("code", r'''
# Download base archive + patch to local VM disk (fast, not Drive) and verify SHA-256 from the record.
import subprocess, hashlib, shutil
RAW = pathlib.Path('/content/dji_raw'); RAW.mkdir(exist_ok=True)
FILES = {
  'UAV_Acoustic_Dataset_v1.1.0_Data_and_Experiments_compressed.zip':
      '938de69c4b3631b70519e3f2a759f7161f781d5022a11c1c33be8836532648df',
  'UAV_Acoustic_Dataset_v1.1.0_Maintenance_Patch_20261109.zip':
      'f7d75e16f6b200d4478bd329f1ca583fb9d3295168c60116ca1515058e048e30',
}
print(shutil.disk_usage('/content'))
for name, sha in FILES.items():
    dst = RAW / name
    if not dst.exists() or (RAW / (name + '.aria2')).exists():
        url = f'https://zenodo.org/records/23613504/files/{name}?download=1'
        aria2(url, RAW, name)
    h = hashlib.sha256()
    with open(dst, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    ok = h.hexdigest() == sha
    print(name, dst.stat().st_size / 1e9, 'GB', 'SHA256 OK' if ok else 'SHA256 MISMATCH!')
    assert ok, 'checksum mismatch: re-download'
progress_mark(OUT, 'download_verified')
'''),
    ("code", r'''
# INSPECTION 1: archive layout. Read this output before running the processing cells.
import zipfile, collections, re, io, json
BASE = RAW / 'UAV_Acoustic_Dataset_v1.1.0_Data_and_Experiments_compressed.zip'
PATCH = RAW / 'UAV_Acoustic_Dataset_v1.1.0_Maintenance_Patch_20261109.zip'
zb = zipfile.ZipFile(BASE)
names = zb.namelist()
print('entries:', len(names))
# The archive may have a single top-level folder; detect the prefix that contains dataset/
prefixes = collections.Counter(n.split('dataset/')[0] for n in names if 'dataset/' in n)
print('prefix before dataset/:', prefixes.most_common(3))
PREFIX = prefixes.most_common(1)[0][0]
wavs = [n for n in names if n.startswith(PREFIX + 'dataset/') and n.lower().endswith('.wav')]
print('dataset WAVs:', len(wavs), '(expected 4368)')
print('top dirs under dataset/:', collections.Counter(n[len(PREFIX)+8:].split('/')[0] for n in names if n.startswith(PREFIX+'dataset/')).most_common(20))
for n in wavs[:20]: print('  ', n)
meta = [n for n in names if n.startswith(PREFIX + 'dataset/metadata/')]
print('metadata files:', len(meta)); [print('  ', n, zb.getinfo(n).file_size) for n in meta[:50]]
jsons = [n for n in names if n.startswith(PREFIX + 'dataset/') and n.endswith('.json') and '/metadata/' not in n]
print('per-recording JSON docs:', len(jsons), '(expected 273)'); [print('  ', n) for n in jsons[:5]]
'''),
    ("code", r'''
# INSPECTION 2: metadata tables + one recording JSON document.
import pandas as pd, json
tables = {}
for n in meta:
    if n.endswith('.csv'):
        df = pd.read_csv(io.BytesIO(zb.read(n)))
        tables[n] = df
        print('\n==', n, df.shape); print(df.head(3).to_string()[:2000])
    elif n.endswith('.json') or n.endswith('.jsonl'):
        txt = zb.read(n).decode('utf-8', 'replace')
        print('\n==', n, len(txt), 'chars'); print(txt[:1500])
if jsons:
    print('\n== example recording JSON', jsons[0]); print(zb.read(jsons[0]).decode('utf-8', 'replace')[:3000])
'''),
    ("code", r"""
# INSPECTION 3: label / grouping columns from dataset/metadata/*.csv (authoritative; 16 Dec 2026 run:
# design_scope = 200 uav_condition_grid / 28 background_recording / 45 controlled_replay_negative_control).
T = {pathlib.PurePosixPath(n).stem: tables[n] for n in tables}
rec, des, fil = T['recordings'], T['experimental_design'], T['files']
D = rec.merge(des[['recording_id', 'design_scope', 'split_group_id']], on='recording_id', how='left')
for c in ['design_scope', 'has_uav', 'scene_type', 'qc_status', 'is_duplicate_file', 'environment_grid_id', 'observation_role']:
    print(f'\n-- {c}'); print(D[c].value_counts(dropna=False).to_string())
print('\n-- design_scope x has_uav'); print(pd.crosstab(D.design_scope, D.has_uav))
print('split_group_id non-null:', D.split_group_id.notna().sum(), '| nominal conditions:', D.nominal_condition_id.nunique(),
      '| recordings per condition:', D.groupby('nominal_condition_id').size().value_counts().to_dict())
print('hours per design_scope:', (D.groupby('design_scope').duration_seconds.sum() / 3600).round(2).to_dict())
"""),
    ("md", r"""
## CONFIG — check against the inspection output above

Labels come from `design_scope` in `dataset/metadata/experimental_design.csv` (must agree with `has_uav`):
`uav_condition_grid` → `drone`; `background_recording` → `arka_plan`; `controlled_replay_negative_control` (loudspeaker
replays of non-drone sounds) → `arka_plan`, **train only**. Groups (never split): `split_group_id` → else
`nominal_condition_id` (two takes of the same condition stay together) → else `session_id`. WAV ↔ (recording, channel)
from `files.csv`. (The per-recording JSON auto-detect was dropped: `dataset/` also holds 5 build-report JSONs.)
"""),
    ("code", r"""
import random
CHANNELS = [0, 8]          # one mic from each array arm (x arm 0-7, y arm 8-15)
SPLIT_FRACTIONS = {'train': 0.70, 'val': 0.15, 'test': 0.15}
SEED = 42
KEY_RECORDING_ID = 'recording_id'
LABEL_OF_SCOPE = {'uav_condition_grid': ('drone', False), 'background_recording': ('arka_plan', False),
                  'controlled_replay_negative_control': ('arka_plan', True)}   # replays: train only
R = D.copy()
R['label'] = R.design_scope.map(lambda s: LABEL_OF_SCOPE[s][0])
R['train_only'] = R.design_scope.map(lambda s: LABEL_OF_SCOPE[s][1])
R['group'] = R.split_group_id.fillna(R.nominal_condition_id).fillna(R.session_id).astype(str)
assert (R.label == 'drone').sum() == 200 and R.label.notna().all()
assert (R.label == 'drone').eq(R.has_uav).all()
W = fil.rename(columns={'recording_id': 'recording', 'channel_index': 'channel'})
W['zip_path'] = PREFIX + 'dataset/' + W.relative_path
assert len(W) == 4368 and W.zip_path.isin(set(names)).all() and W.groupby('recording').channel.nunique().eq(16).all()
# group-wise split stratified by label (by duration); replays forced to train. Saved to Drive and REUSED on every rerun.
SPLITS = OUT / '_splits.csv'
rng = random.Random(SEED); split_of_group = {}
for label in ['drone', 'arka_plan']:
    sub = R[(R.label == label) & (~R.train_only)]
    groups = sorted(sub.group.unique()); rng.shuffle(groups)
    sizes = sub.groupby('group').duration_seconds.sum(); total, acc = sizes.sum(), 0
    for g in groups:
        frac = acc / total
        split_of_group[(label, g)] = 'test' if frac < SPLIT_FRACTIONS['test'] else ('val' if frac < SPLIT_FRACTIONS['test'] + SPLIT_FRACTIONS['val'] else 'train')
        acc += sizes[g]
R['split'] = ['train' if t else split_of_group[(l, g)] for l, g, t in zip(R.label, R.group, R.train_only)]
if SPLITS.exists():
    prev = pd.read_csv(SPLITS, dtype=str).set_index('recording')['split']
    R['split'] = R[KEY_RECORDING_ID].astype(str).map(prev)
    assert R['split'].notna().all(), 'saved split does not cover all recordings: delete _splits.csv only if you mean it'
    print('reused saved split from Drive')
else:
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(R.assign(recording=R[KEY_RECORDING_ID].astype(str))[['recording', 'label', 'group', 'split', 'train_only']], SPLITS)
    progress_mark(OUT, 'split_saved')
assert R.groupby('group').split.nunique().max() == 1
print(R.groupby(['label', 'split']).agg(recordings=('recording_id', 'size'), groups=('group', 'nunique'),
                                        hours=('duration_seconds', lambda s: round(s.sum() / 3600, 2))))
"""),
    ("code", RESAMPLE_HELPERS),
    ("code", r'''
# Extract chosen channels straight from the zip, resample, write WAVs + manifest.
from tqdm.auto import tqdm
OUT.mkdir(parents=True, exist_ok=True)
meta_cols = [c for c in R.columns if any(k in c.lower() for k in ('height', 'distance', 'site', 'date', 'session', 'azimuth', 'snr', 'source'))]
Ridx = R.set_index(KEY_RECORDING_ID)
out_rows = []
sel = W[W.channel.isin(CHANNELS)].sort_values(['recording', 'channel'])
for _, w in tqdm(sel.iterrows(), total=len(sel)):
    r = Ridx.loc[w.recording]
    safe = re.sub(r'[^a-z0-9_-]', '_', str(w.recording).lower())
    rel = f"{r['split']}/{r['label']}/dji_{safe}_ch{w.channel:02d}.wav"
    if (OUT / rel).exists() and (OUT / rel).stat().st_size > 44:        # finished in an earlier run
        n_samples = ((OUT / rel).stat().st_size - 44) // 2
    else:
        x, sr = read_wav_bytes(zb.read(w.zip_path))
        y = to_16k(x[:, 0], sr)
        write_wav16(OUT / (rel + '.part'), y); (OUT / (rel + '.part')).replace(OUT / rel)   # atomic
        n_samples = len(y)
    row = {'file': rel, 'label': r['label'], 'split': r['split'], 'group': f"dji_{r['group']}",
           'source': 'dji_flip', 'licence': 'CC BY 4.0', 'recording': w.recording, 'channel': w.channel,
           'duration_s': round(n_samples / 16000, 3), 'train_only': bool(r['train_only'])}
    row.update({f'meta_{c}': r[c] for c in meta_cols})
    out_rows.append(row)
    if len(out_rows) % 50 == 0:
        save_csv(pd.DataFrame(out_rows), OUT / 'manifest.partial.csv')
M = pd.DataFrame(out_rows)
save_csv(M, OUT / 'manifest.csv')
save_csv(R, OUT / 'recordings_metadata.csv')
progress_mark(OUT, 'wavs_written', n=len(M))
print(M.groupby(['split', 'label']).agg(n=('file', 'size'), hours=('duration_s', lambda s: s.sum() / 3600)))
'''),
    ("code", r'''
# Copy licence/citation files next to the data, then delete the raw archives from the VM.
for n in names:
    if n.startswith(PREFIX) and pathlib.PurePosixPath(n).name in ('LICENSE.txt', 'CITATION.cff', 'README.md') and n.count('/') <= PREFIX.count('/') + 1:
        (OUT / ('upstream_' + pathlib.PurePosixPath(n).name)).write_bytes(zb.read(n))
zp = zipfile.ZipFile(PATCH)
for n in zp.namelist():
    if pathlib.PurePosixPath(n).name in ('CITATION.cff', 'MAINTENANCE_20261109.md'):
        (OUT / ('patch_' + pathlib.PurePosixPath(n).name)).write_bytes(zp.read(n))
(OUT / 'ATTRIBUTION.txt').write_text(
  'Wang H., Chen P., Chen Z., Liu Y. (2026). A 16-Channel Acoustic Dataset for Passive Ground-Based Monitoring of '
  'Small Drones (v1.1.0, maintenance patch 2026-11-09). Zenodo. https://doi.org/10.5281/zenodo.23613504. '
  'Licence: CC BY 4.0. Changes: channels ' + str(CHANNELS) + ' only, resampled 48 kHz -> 16 kHz, re-split by recording.\n')
zb.close(); zp.close()
(OUT / 'manifest.partial.csv').unlink(missing_ok=True)
progress_mark(OUT, 'done', channels=CHANNELS)
shutil.rmtree(RAW)
print('raw archives deleted from the VM;', shutil.disk_usage('/content'))
'''),
    ("md", "## Summary (works on its own after a reconnect: reads only Drive)"),
    ("code", r'''
import pandas as pd, pathlib, json
from google.colab import drive; drive.mount('/content/drive')
OUT = pathlib.Path('/content/drive/MyDrive/kulaknobet/data/dji_flip')
M = pd.read_csv(OUT / 'manifest.csv')
missing = [f for f in M.file if not (OUT / f).exists()]
print('files in manifest:', len(M), '| missing on Drive:', len(missing))
print('\nper split / label (files, recordings, minutes):')
print(M.groupby(['split', 'label']).agg(files=('file', 'size'), recordings=('recording', 'nunique'),
                                        minutes=('duration_s', lambda s: round(s.sum() / 60, 1))))
print('\ntrain-only (loudspeaker replays):', int(M.train_only.sum()), 'files')
print('channels kept:', sorted(M.channel.unique()))
print('licences:', M.licence.value_counts().to_dict())
assert M.groupby('group').split.nunique().max() == 1, 'a recording group spans two splits!'
size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
print('\nDrive size: %.1f MB in %d WAVs' % (size / 1e6, sum(1 for _ in OUT.rglob('*.wav'))))
print('progress:', list(json.loads((OUT / '_progress.json').read_text())))
'''),
]

# ----------------------------------------------------------------------------- 02 FSD50K negatives

FSD = [
    ("md", r'''
# 02 — FSD50K hard negatives (CC0 / CC-BY only, no human voice) → Drive

Source: Fonseca et al., *FSD50K*, Zenodo 10.5281/zenodo.4060432. Per-clip licences in `dev_clips_info_FSD50K.json`.
**Training/validation only — never in `test-seti/`.** Only the dev set is used.

Steps: download dev audio (multi-part zip ≈ 24 GB) + ground truth + metadata to the VM → merge the split zip with `zip -s 0` →
filter clips by licence (CC0 1.0 or CC BY, never NC / Sampling+), by wanted classes, excluding any human-voice/music label and any clip
whose Freesound title/tags mention drones → read only those members from the zip → resample 44.1 kHz → 16 kHz mono →
`MyDrive/kulaknobet/data/fsd50k_neg/` with `manifest.csv` + `attribution.csv`.
'''),
    ("code", MOUNT),
    ("code", PROGRESS),
    ("md", RESUME_MD),
    ("code", r'''
OUT = DRIVE / 'data' / 'fsd50k_neg'
prog = progress_load(OUT)
print(json.dumps(prog, indent=1) if prog else 'no previous progress')
print('ALREADY COMPLETE -> run only the Summary cell' if 'done' in prog else 'not complete -> run all cells')
'''),
    ("code", r'''
import subprocess, shutil
RAW = pathlib.Path('/content/fsd_raw'); RAW.mkdir(exist_ok=True)
print(shutil.disk_usage('/content'))
parts = ['FSD50K.dev_audio.zip'] + [f'FSD50K.dev_audio.z{i:02d}' for i in range(1, 6)] + ['FSD50K.ground_truth.zip', 'FSD50K.metadata.zip']
for p in parts:
    dst = RAW / p
    if not dst.exists() or (RAW / (p + '.aria2')).exists():
        aria2(f'https://zenodo.org/records/4060432/files/{p}?download=1', RAW, p)
    print(p, round(dst.stat().st_size / 1e9, 2), 'GB')
# (optional) verify MD5s against https://zenodo.org/api/records/4060432
import json, urllib.request, hashlib
api = json.load(urllib.request.urlopen('https://zenodo.org/api/records/4060432'))
md5 = {f['key']: f['checksum'].split(':')[1] for f in api['files']}
for p in parts:
    h = hashlib.md5()
    with open(RAW / p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''): h.update(chunk)
    print(p, 'MD5 OK' if h.hexdigest() == md5.get(p) else 'MD5 MISMATCH'); assert h.hexdigest() == md5.get(p)
progress_mark(OUT, 'download_verified')
'''),
    ("code", r'''
# Merge the multi-part zip, then delete the parts to free disk; unpack small metadata zips.
subprocess.run('cd /content/fsd_raw && zip -q -s 0 FSD50K.dev_audio.zip --out dev_audio_full.zip', shell=True, check=True)
for p in parts[:6]: (RAW / p).unlink()
progress_mark(OUT, 'zip_merged')
subprocess.run('cd /content/fsd_raw && unzip -q -o FSD50K.ground_truth.zip && unzip -q -o FSD50K.metadata.zip', shell=True, check=True)
print(sorted(str(p.relative_to(RAW)) for p in RAW.rglob('*') if p.is_file())[:30])
print(shutil.disk_usage('/content'))
'''),
    ("code", r'''
import pandas as pd, re, collections
gt = pd.read_csv(RAW / 'FSD50K.ground_truth' / 'dev.csv')           # fname,labels,mids,split
voc = pd.read_csv(RAW / 'FSD50K.ground_truth' / 'vocabulary.csv', header=None, names=['idx', 'label', 'mid'])
info = json.load(open(RAW / 'FSD50K.metadata' / 'dev_clips_info_FSD50K.json'))
print(gt.shape, len(voc), len(info))
print('licence values:', collections.Counter(v['license'] for v in info.values()).most_common())
VOCAB = set(voc.label)
'''),
    ("md", r'''
## Class lists (edit if needed)
`WANTED` are matched against the real 200-class vocabulary; the next cell prints which ones exist. `EXCLUDE_KEYS` removes the whole
human-voice/body/music family — a clip with *any* such label is dropped even if it also has a wanted label.
'''),
    ("code", r'''
# Specific classes first: a clip is assigned to the FIRST wanted label it carries (drives the per-class cap).
WANTED = ['Motorcycle', 'Truck', 'Bus', 'Car_passing_by', 'Race_car_and_auto_racing', 'Accelerating_and_revving_and_vroom',
          'Idling', 'Engine_starting', 'Engine', 'Car', 'Traffic_noise_and_roadway_noise', 'Motor_vehicle_(road)',
          'Vehicle_horn_and_car_horn_and_honking', 'Siren', 'Mechanical_fan', 'Microwave_oven', 'Drill', 'Power_tool',
          'Sawing', 'Mechanisms', 'Buzz', 'Hiss', 'Insect', 'Cricket', 'Fixed-wing_aircraft_and_airplane', 'Aircraft',
          'Subway_and_metro_and_underground', 'Train', 'Rail_transport', 'Boat_and_Water_vehicle', 'Skateboard', 'Bicycle',
          'Vehicle', 'Thunderstorm', 'Thunder', 'Rain', 'Raindrop', 'Wind', 'Waves_and_surf', 'Ocean', 'Stream', 'Water',
          'Gull_and_seagull', 'Crow', 'Chirp_and_tweet', 'Bird_vocalization_and_bird_call_and_bird_song', 'Bird',
          'Water_tap_and_faucet', 'Sink_(filling_or_washing)', 'Toilet_flush']
# Explicit exclusion list (exact FSD50K labels): any clip carrying ONE of these is dropped, whatever else it has.
EXCLUDE_LABELS = [
  # human voice and body sounds
  'Speech', 'Child_speech_and_kid_speaking', 'Female_speech_and_woman_speaking', 'Male_speech_and_man_speaking',
  'Conversation', 'Chatter', 'Crowd', 'Human_voice', 'Human_group_actions', 'Speech_synthesizer', 'Whispering', 'Shout',
  'Yell', 'Screaming', 'Laughter', 'Giggle', 'Chuckle_and_chortle', 'Cheering', 'Crying_and_sobbing', 'Singing',
  'Female_singing', 'Male_singing', 'Sigh', 'Gasp', 'Breathing', 'Respiratory_sounds', 'Cough', 'Sneeze',
  'Burping_and_eructation', 'Fart', 'Chewing_and_mastication', 'Applause', 'Clapping', 'Finger_snapping', 'Hands',
  'Walk_and_footsteps', 'Run',
  # music and instruments (may contain vocals; not useful negatives)
  'Music', 'Musical_instrument', 'Accordion', 'Acoustic_guitar', 'Bass_drum', 'Bass_guitar', 'Bowed_string_instrument',
  'Brass_instrument', 'Cowbell', 'Crash_cymbal', 'Cymbal', 'Drum', 'Drum_kit', 'Electric_guitar', 'Glockenspiel', 'Gong',
  'Guitar', 'Harmonica', 'Harp', 'Hi-hat', 'Keyboard_(musical)', 'Mallet_percussion', 'Marimba_and_xylophone', 'Organ',
  'Percussion', 'Piano', 'Plucked_string_instrument', 'Rattle_(instrument)', 'Scratching_(performance_technique)',
  'Snare_drum', 'Strum', 'Tabla', 'Tambourine', 'Trumpet', 'Wind_instrument_and_woodwind_instrument']
DRONE_WORDS = re.compile(r'\b(drone|drones|quadcopter|multicopter|multirotor|uav|dji|mavic|phantom)\b', re.I)
present = [w for w in WANTED if w in VOCAB]
EXCLUDED = set(EXCLUDE_LABELS) & VOCAB
print('wanted present:', len(present), '| wanted missing (not in FSD50K):', [w for w in WANTED if w not in VOCAB])
print('exclusion labels not in vocabulary (typos?):', sorted(set(EXCLUDE_LABELS) - VOCAB))
assert not set(present) & EXCLUDED, 'a label is both wanted and excluded'
# review aid: vocabulary labels that look human/music-related but are on neither list
susp = sorted(l for l in VOCAB - EXCLUDED - set(present)
              if any(k in l.lower() for k in ('speech', 'voice', 'sing', 'laugh', 'human', 'music', 'instrument', 'child')))
print('REVIEW (neither wanted nor excluded):', susp)
'''),
    ("code", r'''
MAX_PER_CLASS = 400       # cap clips per wanted class (first-match class) to keep the set balanced and small
MAX_SECONDS = 30.0        # crop long clips
def licence_ok(u):
    u = u.lower()
    return 'publicdomain/zero' in u or re.search(r'/licenses/by/\d', u) is not None
def licence_name(u):
    u = u.lower()
    if 'publicdomain/zero' in u: return 'CC0-1.0'
    m = re.search(r'/licenses/by/(\d\.\d)', u); return f'CC-BY-{m.group(1)}' if m else 'UNKNOWN'
sel, per_class = [], collections.Counter()
stats = collections.Counter()
for _, r in gt.sample(frac=1.0, random_state=42).iterrows():
    labels = r['labels'].split(',')
    meta = info.get(str(r['fname']), {})
    if not licence_ok(meta.get('license', '')): stats['licence'] += 1; continue
    if any(l in EXCLUDED for l in labels): stats['voice/music/body'] += 1; continue
    text = ' '.join([meta.get('title', ''), meta.get('description', '') or '', ' '.join(meta.get('tags', []) or [])])
    if DRONE_WORDS.search(text): stats['drone words'] += 1; continue
    hit = next((w for w in present if w in labels), None)
    if hit is None: stats['not wanted'] += 1; continue
    if per_class[hit] >= MAX_PER_CLASS: stats['cap'] += 1; continue
    per_class[hit] += 1
    sel.append({'fname': str(r['fname']), 'class': hit, 'fsd_labels': r['labels'], 'fsd_split': r['split'],
                'licence': licence_name(meta['license']), 'licence_url': meta['license'],
                'uploader': meta.get('uploader', ''), 'title': meta.get('title', '')})
S = pd.DataFrame(sel)
OUT.mkdir(parents=True, exist_ok=True)
SEL = OUT / '_selection.csv'
if SEL.exists():                      # keep the exact same clip list across reruns
    S = pd.read_csv(SEL, dtype={'fname': str})
    print('reused saved selection from Drive:', len(S), 'clips')
else:
    save_csv(S, SEL); progress_mark(OUT, 'selection_saved', n=len(S))
    print('dropped:', dict(stats))
print('selected:', len(S)); print(S['class'].value_counts().to_dict())
print(S.licence.value_counts())
'''),
    ("code", RESAMPLE_HELPERS),
    ("code", r'''
import zipfile
from tqdm.auto import tqdm
OUT.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(RAW / 'dev_audio_full.zip')
member = {pathlib.PurePosixPath(n).stem: n for n in z.namelist() if n.endswith('.wav')}
rows = []
for _, s in tqdm(S.iterrows(), total=len(S)):
    split = 'val' if s.fsd_split == 'val' else 'train'
    rel = f'{split}/fsd50k_{s.fname}.wav'
    if (OUT / rel).exists() and (OUT / rel).stat().st_size > 44:     # finished in an earlier run
        n_samples = ((OUT / rel).stat().st_size - 44) // 2
    else:
        x, sr = read_wav_bytes(z.read(member[s.fname]))
        x = x.mean(axis=1)[: int(MAX_SECONDS * sr)]
        y = to_16k(x, sr)
        write_wav16(OUT / (rel + '.part'), y); (OUT / (rel + '.part')).replace(OUT / rel)   # atomic
        n_samples = len(y)
    rows.append({'file': rel, 'label': 'arka_plan', 'split': split, 'group': f'fsd50k_{s.fname}', 'source': 'fsd50k',
                 'licence': s.licence, 'fsd_class': s['class'], 'fsd_labels': s.fsd_labels, 'duration_s': round(n_samples / 16000, 3)})
    if len(rows) % 200 == 0:
        save_csv(pd.DataFrame(rows), OUT / 'manifest.partial.csv')
M = pd.DataFrame(rows); save_csv(M, OUT / 'manifest.csv')
A = S.assign(freesound_url=S.fname.map(lambda f: f'https://freesound.org/s/{f}/'))
save_csv(A[['fname', 'title', 'uploader', 'licence', 'licence_url', 'freesound_url']], OUT / 'attribution.csv')
(OUT / 'manifest.partial.csv').unlink(missing_ok=True)
progress_mark(OUT, 'wavs_written', n=len(M))
(OUT / 'ATTRIBUTION.txt').write_text(
  'FSD50K (Fonseca, Favory, Pons, Font, Serra 2022), https://doi.org/10.5281/zenodo.4060432. Only clips licensed CC0-1.0 or '
  'CC-BY are used; per-clip authors/licences in attribution.csv. Changes: mono, cropped to <=30 s, resampled to 16 kHz. '
  'Used for TRAINING/VALIDATION ONLY, never in test-seti/.\n')
z.close()
print(M.groupby(['split', 'fsd_class']).size().unstack(0).fillna(0).astype(int))
print('hours:', M.duration_s.sum() / 3600)
'''),
    ("code", r'''
# Delete raw FSD50K from the VM.
progress_mark(OUT, 'done')
shutil.rmtree(RAW)
print('raw FSD50K deleted from the VM;', shutil.disk_usage('/content'))
'''),
    ("md", "## Summary (works on its own after a reconnect: reads only Drive)"),
    ("code", r'''
import pandas as pd, pathlib, json, re
from google.colab import drive; drive.mount('/content/drive')
OUT = pathlib.Path('/content/drive/MyDrive/kulaknobet/data/fsd50k_neg')
M = pd.read_csv(OUT / 'manifest.csv'); A = pd.read_csv(OUT / 'attribution.csv', dtype={'fname': str})
missing = [f for f in M.file if not (OUT / f).exists()]
print('clips:', len(M), '| missing on Drive:', len(missing), '| attribution rows:', len(A))
print('\nlicences:', M.licence.value_counts().to_dict())
assert set(M.licence) <= {'CC0-1.0', 'CC-BY-3.0', 'CC-BY-4.0'}, 'unexpected licence!'
bad = M[M.fsd_labels.str.contains(r'speech|voice|singing|laughter|shout|scream|whisper|music|crowd|chatter', case=False, regex=True)]
print('clips with a voice/music label (must be 0):', len(bad)); assert len(bad) == 0
print('\nper class (clips / minutes):')
print(M.groupby('fsd_class').agg(clips=('file', 'size'), minutes=('duration_s', lambda s: round(s.sum() / 60, 1))).sort_values('clips', ascending=False).to_string())
print('\nper split:', M.split.value_counts().to_dict(), '| total hours: %.2f' % (M.duration_s.sum() / 3600))
print('uploaders to credit:', A.uploader.nunique())
size = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
print('Drive size: %.1f MB' % (size / 1e6))
print('progress:', list(json.loads((OUT / '_progress.json').read_text())))
print('REMINDER: FSD50K is training/validation only, never test-seti/.')
'''),
]

# ----------------------------------------------------------------------------- 03 training

TRAIN = [
    ("md", r"""
# 03 — Train the KulakNöbet CNN (docs/04) and export ONNX + calibration windows

Uses **the same NumPy front-end** (`src/ozellik.py` + `src/mel_filtre.npy`) as the board. Data sources are optional:
whatever exists under `MyDrive/kulaknobet/data/` (`itu_aris/`, `dji_flip/`, `fsd50k_neg/`, later `own/`) is used.

**Disconnect-safe:** the run folder name is fixed (`RUN_NAME`) and `egit.py --devam` resumes from the per-epoch
checkpoint on Drive. After a disconnect: reconnect, *Run all* again.

`QUICK_GATE = True` → short ITU-ARIS-only run (≈ 15 epochs) whose only purpose is the **compile gate**
(INT8 vs FP32 fidelity), so the gate does not wait for DJI Flip / FSD50K. Then set it to False for the real model.
Outputs → `MyDrive/kulaknobet/runs/<RUN_NAME>/`. Runtime: **GPU (T4 or better)**.
"""),
    ("code", MOUNT),
    ("code", r"""
QUICK_GATE = True          # True: ITU-only gate model; False: full model
STAGE = 1                  # 1: public data only (= zero-shot model). 2: fine-tune STAGE1_RUN on our-mic data
STAGE1_RUN = 'full_02'     # stage-1 run folder used by stage 2 (full_02 = per-source balanced retrain of full_01)
RUN_NAME = 'gate_itu_01' if QUICK_GATE else ('full_02' if STAGE == 1 else 'stage2_01')  # same name = resume
EPOCHS = 15 if QUICK_GATE else (40 if STAGE == 1 else 12)
"""),
    ("code", r"""
# Code: (1) MyDrive/kulaknobet/code/kulaknobet/ (folder uploaded from the PC), or (2) an uploaded
# MyDrive/kulaknobet/code/kulaknobet_code.zip, or (3) the public fork once it is pushed.
import subprocess, sys, shutil, zipfile
CODE = pathlib.Path('/content/kulaknobet')
if not (CODE / 'src' / 'ozellik.py').exists():
    if (DRIVE / 'code' / 'kulaknobet' / 'src' / 'ozellik.py').exists():
        shutil.copytree(DRIVE / 'code' / 'kulaknobet', CODE, dirs_exist_ok=True)
    elif (DRIVE / 'code' / 'kulaknobet_code.zip').exists():
        zipfile.ZipFile(DRIVE / 'code' / 'kulaknobet_code.zip').extractall('/content')
    else:
        subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/MusaabAlt/challenge-01.git', '/content/c01'], check=True)
        shutil.copytree('/content/c01/takimlar/kulaknobet', CODE)
print('code dir:', CODE); assert (CODE / 'src' / 'ozellik.py').exists() and (CODE / 'training' / 'egit.py').exists()
assert '--kaynak-denge' in (CODE / 'training' / 'egit.py').read_text(), 'old egit.py (before 16 Dec per-source balance): upload a fresh kulaknobet_code.zip'
# onnx for export; onnxsim optional here (derle.py re-runs onnxsim in WSL). Colab side only, never on the board.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxsim'])
"""),
    ("code", r"""
# Data -> local VM disk. Preferred: one zip per source on Drive (data/<source>.zip with top folder <source>/;
# 16 Dec 2026: rsync of 1000+ small files from the Drive mount failed with exit 11). Fallback: rsync the folder
# (3 tries); ITU ARIS can also be downloaded and prepared here.
# Stage 1 never sees our-mic data in TRAINING (egit.py refuses); stage 2 adds data/own.zip (_wsl/asama2_hazirla.sh:
# re-recordings + own backgrounds + hall A; hall B is test-only and is rejected outside the test split).
SOURCES = ['itu_aris'] if QUICK_GATE else (['itu_aris', 'dji_flip', 'fsd50k_neg'] + (['own'] if STAGE == 2 else []))
LOCAL = pathlib.Path('/content/data'); LOCAL.mkdir(exist_ok=True); manifests = []
for d in SOURCES:
    zp, src = DRIVE / 'data' / f'{d}.zip', DRIVE / 'data' / d
    if not (LOCAL / d / 'manifest.csv').exists():
        if zp.exists():
            shutil.copy(zp, f'/content/{d}.zip'); zipfile.ZipFile(f'/content/{d}.zip').extractall(LOCAL)
            pathlib.Path(f'/content/{d}.zip').unlink()
        elif (src / 'manifest.csv').exists():
            for k in range(3):
                if subprocess.run(['rsync', '-a', '--exclude', '*.part', f'{src}/', f'{LOCAL / d}/']).returncode == 0: break
        elif d == 'itu_aris':
            subprocess.run('mkdir -p /content/itu_raw && cd /content/itu_raw && '
                           'wget -q -O itu.zip "https://zenodo.org/records/22682339/files/itu-aris-lab-acoustic-drone-dataset-v1.0.0.zip?download=1" && '
                           'unzip -q -o itu.zip', shell=True, check=True)
            raw_root = next(p.parent for p in pathlib.Path('/content/itu_raw').rglob('groups.json'))
            subprocess.run([sys.executable, str(CODE / 'training' / 'veri_hazirla_itu.py'), '--giris', str(raw_root), '--cikis', str(LOCAL / d)], check=True)
    ok = (LOCAL / d / 'manifest.csv').exists()
    if ok: manifests.append(str(LOCAL / d / 'manifest.csv'))
    print(d, 'used' if ok else 'MISSING')
assert len(manifests) == len(SOURCES), 'a data source is missing (see above)'
print(subprocess.run('du -sh /content/data/*; df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout)
"""),
    ("code", r"""
# Train. Prints every epoch; the log is copied to Drive every 30 s. After a disconnect rerun all cells: --devam resumes.
RUN = DRIVE / 'runs' / RUN_NAME; RUN.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, str(CODE / 'training' / 'egit.py'), '--manifest', *manifests, '--cikis', str(RUN),
       '--epok', str(EPOCHS), '--batch', '128', '--cihaz', 'cuda', '--isci', '2', '--tohum', '1234', '--fa-butce', '0.02',
       '--devam', '--asama', str(STAGE)]
if not QUICK_GATE:
    # 16 Dec (full_01 lesson): per-source balance (50/50 drone/background inside every source, so no site/mic predicts
    # the label), duration-weighted clips, threshold must hold the FPR budget for every val source
    agirlik = 'dji_flip=1.5,itu_aris=0.75,fsd50k=1' + (',own_rerecord=3,hall_a=3,own_bg=3' if STAGE == 2 else '')
    cmd += ['--kaynak-denge', '--kaynak-agirlik', agirlik, '--klip-tavan-s', '600', '--esik-modu', 'kaynak',
            '--esik-min-negatif', '100', '--val-pencere', '60']
if STAGE == 2:
    cmd += ['--baslangic', str(DRIVE / 'runs' / STAGE1_RUN), '--lr', '3e-4', '--kendi-karisim', '0.7']
print(' '.join(cmd))
import time
log_path = f'/content/{RUN_NAME}_stdout.log'
proc = subprocess.Popen(cmd, stdout=open(log_path, 'a'), stderr=subprocess.STDOUT)
seen = 0
while True:
    done = proc.poll() is not None
    lines = open(log_path).read().splitlines()
    for l in lines[seen:]:
        if not l.startswith('[veri] {'): print(l[:400])
    seen = len(lines)
    shutil.copy(log_path, RUN / 'train_stdout.log')
    if done: break
    time.sleep(30)
assert proc.returncode == 0, f'training failed rc={proc.returncode} (see {RUN}/train_stdout.log)'
"""),
    ("code", r"""
# Summary + download the 5 files for the WSL gate (derle.py / tidl_karsilastir.py / model_kur.py) to the PC.
import json
log = json.load(open(RUN / 'egitim_log.json'))
print(json.dumps(log['ozet'], indent=1))
e = json.load(open(RUN / 'esik.json')); assert e['t_off'] < e['t_on'], e
OUTF = ['model.onnx', 'calib_200.npy', 'normalizasyon.json', 'esik.json', 'egitim_log.json']
zp = f'/content/{RUN_NAME}_out.zip'
with zipfile.ZipFile(zp, 'w') as z:
    for n in OUTF: z.write(RUN / n, n)
shutil.copy(zp, RUN / f'{RUN_NAME}_out.zip')
from google.colab import files; files.download(zp)
print('-> unzip into staging/_colab_geri/' + RUN_NAME + '/  then WSL:  RUN=' + RUN_NAME + ' bash staging/_wsl/gercek_kapi.sh')
"""),
]


def main() -> None:
    for ad, hucreler in (("01_dji_flip.ipynb", DJI), ("02_fsd50k_negatives.ipynb", FSD), ("03_train.ipynb", TRAIN)):
        yol = BURASI / ad
        with open(yol, "w", encoding="utf-8", newline="\n") as f:
            json.dump(nb(hucreler), f, ensure_ascii=False, indent=1)
            f.write("\n")
        json.load(open(yol, encoding="utf-8"))  # parse check
        print("wrote", yol.name, len(hucreler), "cells")


if __name__ == "__main__":
    main()
