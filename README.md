# Face recognition attendance · public-data prototype

This implements Phase A of the [frozen plan](FACE_RECOGNITION_ATTENDANCE_PLAN.md): one existing enrollment image, one immutable anchor, and open-set **1:N** identification. The completed [held-out baseline](docs/baseline_results.md) includes every failed enrollment and rejected probe. No student data was used.

## Run the built demo

From this folder on the build laptop:

```bash
bash scripts/desk serve
```

Open **http://127.0.0.1:5050**, sign in as `operator`, and use the password file named by the launcher. The local SQLite demo is already initialized with the 25-person public roster, 20 usable anchors and a sample public-image attendance record. The desk shows attendance, independent manual ID/card fallback, evaluation results, and the access log. [Dashboard screenshot](docs/attendance_desk.png).

To identify a genuine **probe** against that gallery:

```bash
bash scripts/desk probe LFW/lfw-deepfunneled/lfw-deepfunneled/Roger_Federer/Roger_Federer_0011.jpg
```

Add `--record` to write a recognized result. A repeated scan does not create a second entry for the same identity, gate and business day. An unknown, missing face, multiple faces or poor-quality input cannot create a face attendance record. A person whose enrollment failed is still on the manual roster. The RFID option records an operator's independent card check; it is not a reader driver.

## Install on a fresh machine

1. Use Python 3.11 (tested on Linux x86-64). Create the environment and install the tested package set:

   ```bash
   python3.11 -m venv .venv
   .venv/bin/python -m pip install -r requirements-tested.txt
   ```

   With `uv`, use `uv venv --python 3.11 .venv` and `uv pip install --python .venv/bin/python -r requirements-tested.txt`. `requirements.txt` lists the direct runtime dependencies.
2. Supply the [InsightFace buffalo_sc model pack](https://github.com/deepinsight/insightface/tree/master/model_zoo) under `~/.insightface/models/buffalo_sc/`. Both `det_500m.onnx` (SCRFD with keypoints) and `w600k_mbf.onnx` (ArcFace embedding) are required. The build used the existing local files; the app does not download weights. The exact SHA-256 digests are in `artifacts/baseline/frozen.json`. Review upstream pretrained-weight and dataset terms separately from software licenses before use beyond research.
3. Supply LFW at `LFW/lfw-deepfunneled/lfw-deepfunneled/<identity>/*.jpg`. The provided copy contains **13,233 images of 5,749 identities**; inventory counts matched `LFW/lfw_allnames.csv`. Keep the supplied `artifacts/baseline/` for the completed run.
4. On a fresh install, initialize once:

   ```bash
   bash scripts/desk init --size 25
   bash scripts/desk serve
   ```

   The launcher generates an owner-only key and operator password under `${XDG_CONFIG_HOME:-$HOME/.config}/lfw-attendance-demo/`, separate from `runtime/attendance.sqlite`. Keep that key across restarts. Initialization never overwrites an existing database. The dashboard does not need the embedding key.

### Attendance rules

Default: a single demo gate, UTC, open all day with no ordinary late cutoff. Configure rules at initialization, e.g. `bash scripts/desk init --size 100 --gate north --zone Asia/Kolkata --opens 18:00 --closes 02:00 --grace 30`. An overnight session belongs to its opening date; closing time is exclusive. Outside-hours attempts are audited without marking attendance. Equal start/end times mean 24 hours. Real gate schedules must come from the hostel.

Advanced: `python -m prototype.demo --help` inside the virtual environment exposes `--db` and `--models`; the raw CLI takes a Fernet key via `ATTENDANCE_KEY`. For the dashboard use `ATTENDANCE_DB`, `ATTENDANCE_RUN` and `ATTENDANCE_ADMIN_PASSWORD`.

## Reproduce the offline evaluation

The baseline artifacts already exist. To reproduce on the same public split, use a **new run directory**:

```bash
source .venv/bin/activate
run=artifacts/reproduction
python -m prototype.evaluate split     --run "$run" --seed 74219 --sizes 25 100 250 --unknown 400
python -m prototype.evaluate develop   --run "$run"
python -m prototype.evaluate calibrate --run "$run"
python -m prototype.evaluate final     --run "$run"
python -m prototype.report             --run "$run"
```

- `manifest.json`: exact identity lists, relative paths, file hashes and gallery ordering. Development, calibration and final are identity-disjoint. Each selects 250 multi-image identities and 400 other identities. For a selected known identity, all photos other than its single gallery image are genuine probes. Every selected unknown person's photos are unknown probes. Byte-identical selected images are disallowed.
- `development.json`: independent pipeline sanity-check, without a decision threshold.
- `calibration.json`, `frozen.json`: cosine scores and a threshold per **requested** gallery size. Minimize empirical `FNIR + FPIR` (equal class weight), then prefer lower FPIR and a higher threshold. This is a research operating point, not a hostel risk policy.
- `final.json`: one held-out evaluation against the frozen thresholds; exact errors, acquisition failures, nearest IDs/scores, counts and timing summaries. No model training, threshold tuning or gallery substitutions on final identities. Published artifacts refuse overwrite.
- `python -m prototype.report` derives the human-readable report from those artifacts without rerunning recognition. It includes a fixed-probe comparison across sizes.

The pipeline uses ONNX Runtime CPU, 640×640 SCRFD detection, five-landmark similarity alignment to 112×112, basic brightness/blur checks, and normalized 512-D embeddings. No face or multiple detections after NMS means abstain, including during enrollment. Rank-1 is computed **before** the rejection threshold; an accepted wrong ID contributes to FNIR for a genuine probe, not to unknown-person FPIR. Counts are per image, so frequent identities have more weight. Calibration and final have different numbers of usable anchors, which are reported separately.

## Camera and experimental liveness

On an authorized demo setup, run:

```bash
bash scripts/desk camera --device 0 --frames 150 --preview
```

This measures actual camera-read-to-result latency, detection-only FPS, embedding and gallery matching times. `--preview` is optional; `q` ends a preview early. Frames are not saved. Use `--record` only for intended demo attendance. A live scan against a public LFW gallery will normally be unknown. Offline timings are **not** webcam measurements.

The passive experiment runs separately: `.venv/bin/python -m prototype.liveness`. It displays aligned texture and inter-frame motion. An optional `--challenge` prompts a randomized head turn and return for a secondary experiment. Neither signal authenticates a person, resolves an unknown match, or writes attendance. No presentation-attack validation was performed. Template refresh, upper-face scoring and landmark-ratio matching are not part of Phase A.

## Verification and handoff

```bash
.venv/bin/python -m pytest -q
```

The tests cover split separation, error accounting and calibration ties, empty/failed recognition routing, immutable encrypted storage, attendance deduplication, overnight rules, dashboard authentication and verified fallback. The full LFW run and a real-model public probe also exercised inference end to end.

- [Measured baseline and limitations](docs/baseline_results.md)
- [Authority briefing and pilot decision](docs/pitch_deck.md)
- [Storage, access and deletion](docs/privacy_policy.md)
