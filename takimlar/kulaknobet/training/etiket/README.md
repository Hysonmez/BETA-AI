# etiket/ — labelling pipeline for the 18 Dec 2026 two-device recordings

The model is NOT the labeller. Order (run from the staging working folder, `KN_STAGING=<folder>`; raw audio is not in
the repo):

1. `analiz.py <in> <name> <out>` — ffprobe metadata, peak/clipping, 16 kHz copy (project resampler), Welch spectra;
   full_01/full_02 FP32 scores stored only as a plotted hint.
2. `hizala.py <ref_16k> <other_16k>` — device offset (envelope + waveform cross-correlation at start and end → drift).
3. `etiketle.py` — harmonic-comb strength (`harmonik.py`) per 0.5 s on both devices; a frame is labelled only if both
   devices agree; Silero VAD speech is dropped. Outdoor bands were then set by hand from both spectrograms (indoor
   thresholds do not transfer) and confirmed by the recordist → `labels_20261218.json`.
4. `ciz.py` — one spectrogram PNG per file with the bands (review by the recordist before training).
5. `manifest_yap.py labels.json <analiz> <out>` — ±3 s guard around every transition / drop, 60 s time blocks shared
   by both devices (same split), icsalon → train/val (every 5th block val), acikhava → test only; far-range slice →
   separate report-only manifest. Summary: `ozet_tablo_20261218.md`.
6. `kaynak_skor.py`, `akis_olcum.py` — per-source window metrics and continuous outdoor alarm measurement
   (measurement only, never a tuning input).
7. 20 Dec (three devices: dji + iphone + usbc): `salon20_hazirla.py <dir> <out>` runs steps 1-4 for one hall session
   recorded by any number of devices (a frame is labelled only if ALL devices agree) and marks the last 180 s of
   labelled drone as a test-only tail (`test_after_s` in labels.json, honoured by `manifest_yap.py`);
   `arka_manifest.py <dir> <out> --test <place> [--val <place>]` turns drone-off background recordings
   (`arka-<place>-<device>.*`) into per-device own-mic negatives split by place.
8. 20 Dec room session (drone OFF; dji + iphone + Lark M2 recorded at once; used only by the stage-3 trial, which was
   NOT installed): `oda20.py skor|ciz|kes` — stage2b scores + VAD per device, aligned spectrograms, clips on fixed
   30 s slots of the DJI clock (same moments in the same split on every device); segments (quiet / fan / dryer /
   replay, train/val) in `segments_oda_20261220.json`, set from level + spectrogram. `oda_olc.py <run>...` — window
   FPR and time in alarm (deployed k-of-n rule) per device and block (measurement only).
