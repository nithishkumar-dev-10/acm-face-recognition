# Face Recognition Attendance System — Project Plan (Frozen)

**Project:** Face Recognition Based Attendance System for College Hostel  
**Status:** Frozen for implementation  
**Goal:** Fix recognition failures caused by student appearance changes (haircuts, facial hair, glasses, weight change, aging) using only already-taken student data provided by authorities, with no new photos ever required from students.

---

## 1. Problem Statement & Core Constraints

The existing face-recognition attendance system sometimes fails when students change their appearance (haircut, beard, glasses, etc.). A single static photo enrolled once becomes "stale," causing false negatives (a present student is not recognized).

**Non-negotiable constraints:**
- Authorities will provide **only already-taken data** (e.g., ID photos, admission photos) — **no new photos can be taken from actual students**
- Authorities will provide data **only after the model is proven** on public/volunteer data
- Students **cannot be forced to re-pose** after initial data is obtained
- Real student data is limited to **exactly 1 existing photo per student**
- Current hardware is a standard laptop webcam (no IR/depth sensing available initially)

**Team proposal:** Build and evaluate a fixed-reference 1:N identification prototype using public data first. Evaluate it with exactly 1 gallery image per enrolled identity. Only if the authority is satisfied after seeing the prototype will they consider granting access to already-taken student photos.

**Data availability:** No volunteer dataset is available. All pre-approval evaluation will use public datasets, primarily LFW. The no-new-photos restriction applies to actual students.

**Dataset Strategy (LFW primary, CelebA optional):**

Since no volunteer dataset is available:

- **LFW (downloaded) — PRIMARY dataset:** Use LFW for a custom public-data 1:N evaluation. Select identities with **2+ images** for known gallery identities: use exactly **1 image per identity** in the gallery and the other images as genuine probes. Use identities absent from the gallery as unknown/impostor probes. LFW images are not necessarily newer images or known before/after appearance pairs, so describe this as a limited public-data simulation, not proof of performance on student appearance changes.
- **CelebA (optional complement):** Only if you need attribute-controlled labels (glasses, hair color, facial hair). Not required to start.
- **No volunteer dataset:** Controlled before/after beard or facial-hair testing cannot currently be done. State this limitation in the authority pitch. Do not claim that a later student pilot will close this gap unless the authority provides a lawful, authorized evaluation set containing suitable probe images.
- **Training:** You likely do **not** need to train from scratch. If using pretrained ArcFace/InsightFace models, you run **inference only** — extract embeddings and compare. VGGFace2 or similar is needed only if you later decide to fine-tune weights.
- **Do not delay implementation** hunting for a perfect dataset. Start with LFW now.

---

## 2. Final Architecture

```
Historical enrollment photograph
  Exactly one per student
        ↓
SCRFD face detection and alignment
        ↓
ArcFace embedding extraction
        ↓
Immutable reference (anchor embedding)

Live webcam probe
        ↓
Detection → embedding → quality assessment
        ↓
1:N identification
Similarity matching + calibrated rejection
        ↓
┌─────────────────┬──────────────────┐
|   Recognized    | Uncertain / Unknown |
| Attendance logged | Fallback verification |
└─────────────────┴──────────────────┘

Experimental modules (evaluated separately, NOT in production baseline):
- Upper-face feature analysis
- Facial landmark geometry
- Bounded template adaptation
- Passive and active liveness
```

**Recognition Foundation (Immutable, Production Baseline):**
- Exactly one enrollment image per student
- SCRFD for detection (already working at ~10 FPS)
- ArcFace for embedding extraction
- Immutable anchor: never overwritten, never blended in Phase A

**Experimental Recognition Layer (evaluated separately):**
- Upper-face analysis (forehead, eyebrows, eyes) — more stable under facial-hair changes
- Facial landmark geometry ratios
- Appearance-variation testing (beard, glasses, lighting)
- Bounded template adaptation — Phase B only, after fixed baseline is validated

**Application Layer:**
- Live 1:N identification (one live face compared against entire student gallery)
- Confidence-based rejection (low confidence → secondary scan or manual override)
- Liveness assessment (passive + active)
- Attendance database (SQLite/PostgreSQL)
- Manual / RFID fallback

---

## 3. Protocol Model Layers

| Layer | Purpose | Status |
|-------|---------|--------|
| **Single-image enrollment** | Exactly 1 existing photo per student (ID/admission photo) | Production |
| **Immutable anchor embedding** | Original enrollment embedding is never modified | Production |
| **Bounded template refresh (experimental)** | Working-copy adaptation only after repeated, independently validated matches | Phase B experiment only |
| **Passive liveness** | Texture analysis, natural motion, image quality — runs unattended | **Experimental**; evaluate separately; do not claim spoof protection until tested |
| **Active liveness** | Challenge-response (head turn, blink sequence) only when confidence low or passive inconclusive | Fallback only |
| **Confidence-gated recognition** | Low-confidence matches trigger secondary scan or manual override | Production |
| **Exception handling** | RFID/manual ID fallback; voluntary re-enrollment only if student chooses | Production |
| **Privacy-first storage** | Store **protected biometric embeddings**, not raw photos; access logged | Production |

> **Liveness warning:** Ordinary laptop webcams have limitations. Moiré patterns are not reliably detectable in every display/lighting/camera configuration. Natural motion alone does not prove a face is genuine. Passive liveness is labeled experimental and must be evaluated separately. Do not claim spoof protection until tested.

---

## 4. Evaluation Methodology (1:N Identification)

The hostel system is **1:N identification**, not 1:1 verification. Pairwise accuracy does not automatically translate to gallery identification.

**LFW evaluation protocol (distinct image sets):**
- **Known identities:** Select identities with at least 2 images. Put exactly 1 image per selected identity in the gallery; use their remaining images only as genuine probes.
- **Unknown identities:** Select identities completely absent from the gallery. Their images are unknown/impostor probes. A known person incorrectly matched to another enrolled identity is a wrong identification, not an unknown-person probe.
- **Probe separation:** No probe image may enter the gallery.
- **Identity-level split:** Keep identities disjoint across development/training, threshold-calibration, and final evaluation. Select the rejection threshold using calibration data only, freeze it, then evaluate once on the held-out final partition.
- Record exact image/identity lists, gallery size, genuine and unknown probe counts, and error counts for reproducibility. Call the result a **custom LFW 1:N evaluation**, not an official LFW benchmark score.
- **Acknowledged gap:** LFW does not provide controlled before/after beard or haircut pairs. Do not claim these changes were tested or that a later pilot will close the gap unless suitable authorized evaluation probe data becomes available.

**Metrics to report:**
- **FPIR:** False Positive Identification Rate (impostor incorrectly matched to a gallery subject)
- **FNIR:** False Negative Identification Rate (genuine subject not matched to their own gallery entry)
- **Rank-1 identification rate:** Percentage of correct top-1 matches
- **Wrong identification rate for known probes:** Enrolled people assigned the wrong enrolled identity; report separately from unknown-person false accepts and known-person rejections.
- **Unknown-person rejection:** Report the fraction of unknown probes correctly rejected, alongside the fraction incorrectly assigned a gallery identity.
- **Performance vs. gallery size:** Measure how metrics degrade as the gallery grows from tens to hundreds of students
- **Hardware performance metrics:**
  - Face detection FPS
  - Embedding extraction latency
  - Gallery matching latency
  - Total time from camera frame to identification
- **Baseline-first:** Establish baseline FNIR/FPIR with exactly 1 enrollment image before setting any improvement targets. Do not use arbitrary percentages (e.g., "95%").

**Appearance-change testing:**
- LFW can test variation present in its genuine probe images (such as pose, lighting, and expression), but cannot establish robustness to three-to-four-year changes or controlled beard/haircut changes.
- Synthetic augmentation (rotation, brightness, blur, noise) is an optional image-quality experiment only; it does **not** reproduce semantic changes like facial hair or facial proportions.

---

## 5. Comparison Against Existing College System (New Stage)

This is the reason we are developing the prototype. After obtaining authorized access to real student data:

1. **Identify** the existing detection and recognition models used by the college
2. **Understand** its preprocessing, alignment, and matching thresholds
3. **Test the existing system** on an authorized evaluation set
4. **Test our baseline** on the same evaluation set
5. **Compare failure cases** between the two systems
6. **Introduce our experimental improvements** and measure their effect

Without this comparison, we can demonstrate that our prototype works, but cannot establish that it improves upon the college's current system.

---

## 6. Template Refresh — Safety-First Rollout

**Phase A (baseline):** Fixed, immutable embedding only. No template updates. This is the production-ready starting point.

**Phase B (experimental):** Bounded template adaptation, only after Phase A is validated:
- Anchor embedding remains immutable
- Working copy updated only after **repeated, independently validated matches** (not a single high-confidence scan)
- Strict confidence gate + similarity-to-anchor gate
- Max drift budget from anchor (values to be determined experimentally; 5–10% and alpha 0.01–0.05 are starting hypotheses, not final specifications)
- Automatic revert to anchor if drift budget exceeded

**Do not activate template adaptation yet.** First establish a reliable fixed-reference baseline.

---

## 7. Phase-by-Phase Build Plan

### Phase 1: Research & Requirements (Weeks 1–2)
- Define attendance rules: hostel entry gates, working hours, lateness window
- Define hardware: laptop webcam or USB camera at entry, local server
- Research models: SCRFD/RetinaFace detection, ArcFace embedding, multi-modal liveness
- Set baseline-first metric approach (FPIR, FNIR, Rank-1, gallery-size scaling, latency metrics)

### Phase 2: Prototype with Public Data Only (Weeks 3–6)
> No volunteer dataset is available. Use **LFW** as the primary public dataset for an offline baseline. This evaluation does not validate live-camera performance or liveness.

- Build pipeline: SCRFD detection → ArcFace embedding → 1:N identification
- Implement single-image enrollment with immutable anchor
- **LFW gallery/probe protocol:** Select identities with 2+ images → 1 image per known person = gallery enrollment; remaining images of those identities = genuine probes
- Select identities entirely absent from the gallery as unknown probes; distinguish wrong identification of a known person from false acceptance of an unknown person
- Keep identities disjoint across development, threshold-calibration, and final evaluation; freeze the threshold before final evaluation
- Save split manifests and report gallery size, genuine/unknown probe counts, and error counts; call results a custom LFW 1:N evaluation, not an official LFW benchmark score
- Optionally use **CelebA** for attribute-controlled appearance testing (glasses, facial hair, lighting)
- Implement passive liveness (texture + natural motion) as experimental module
- **Acknowledged gap:** No controlled before/after beard or facial-hair testing is possible with available data. State this limitation in your authority pitch. Revisit only if suitable authorized evaluation probe data becomes available.
- Build SQLite database for embeddings + attendance logs
- Create simple admin UI

### Phase 3: Validation & Baseline Establishment (Weeks 7–8)
- Measure baseline FPIR, FNIR, Rank-1 rate with exactly 1 enrollment image
- Measure hardware performance: detection FPS, embedding latency, matching latency, total time
- Measure performance as gallery size increases
- Report only variation actually present in LFW probes; do not claim validation for beard, haircut, or multi-year changes
- Establish experimentally justified accuracy targets relative to baseline
- Prepare demo video/screenshots for authority pitch

### Phase 4: Authority Proposal (Week 9)
- Offline prototype demo using public LFW data (exactly 1 gallery image per known identity)
- Baseline-relative accuracy report (FPIR, FNIR, Rank-1, gallery scaling, latency)
- Explicitly state: prototype evaluated on public LFW data; real student photos have not been accessed; intended enrollment constraint is one already-taken ID/admission photo per student
- Explicitly state: no forced re-enrollment; students never asked to re-pose
- Privacy policy: protected biometric embeddings (not raw photos), access logs
- Hardware cost estimate
- Request approval + access to already-taken student photos for pilot

### Phase 5: Pilot with Real Student Data (Weeks 10–12)
> Only after authority approval and signed data-access agreement.

- Only after authority approval and applicable privacy, consent, and data-access approvals, use authorized existing data for a limited evaluation; do not assume it includes probe images suitable for appearance-change testing
- Monitor FNIR/FPIR and manual fallback rates only where the approved evaluation data supports those measures
- Run in parallel with existing attendance only if specifically authorized; do not make automated recognition the sole attendance record during the pilot
- Do not activate bounded template refresh until baseline is stable

### Phase 6: Comparison Against Existing College System (after pilot)
- Identify existing college system models, preprocessing, alignment, thresholds
- Test existing system on authorized evaluation set
- Test our baseline on same evaluation set
- Compare failure cases
- Introduce experimental improvements and measure effect

### Live-camera and liveness evaluation (separate from LFW)
- LFW still images evaluate offline recognition only; they cannot validate webcam throughput, live-camera behavior, or liveness.
- Measure detection FPS, embedding-extraction latency, gallery-matching latency, and end-to-end frame-to-result latency on the actual laptop/camera.
- Evaluate liveness separately with an appropriate authorized presentation-attack test setup. Until tested, treat liveness as experimental and make no spoof-protection claims.

### Phase 7: Full Deployment & Maintenance (Ongoing)
- Roll out to full hostel
- No mandatory re-enrollment drives; optional voluntary re-enrollment stations
- Audit logs and accuracy reports monthly
- Consider bounded template refresh only as a controlled experiment after production baseline is proven

---

## 8. Tech Stack

| Component | Recommendation |
|-----------|----------------|
| Language | Python 3.10+ |
| Face Detection | SCRFD (already working ~10 FPS) or RetinaFace |
| Face Recognition | ArcFace (InsightFace/DeepFace) |
| Embedding Storage | Protected biometric embeddings (not raw photos, not cryptographic hashes) |
| Liveness | Passive: texture + natural motion (**experimental**). Active: challenge-response fallback only |
| Database | SQLite (pilot) → PostgreSQL (full scale) |
| Backend | Flask or FastAPI |
| Frontend | Simple HTML or Streamlit admin dashboard |
| Hardware | Laptop webcam / USB camera + entry laptop (no IR/depth initially) |

---

## 9. Risks & Mitigation

| Risk | Mitigation |
|------|------------|
| Only 1 existing photo per student | Fixed immutable anchor; probe-based validation for appearance changes |
| Identity drift from template refresh | Baseline uses immutable anchor only; bounded refresh is separate experiment requiring repeated validated matches |
| Arbitrary accuracy targets | Baseline-driven targets after Phase 3; report FPIR/FNIR/Rank-1 |
| Spoofing with photo/video | Passive liveness is experimental; do not claim spoof protection until tested. Active challenge only when needed. |
| Poor lighting at entry | Match enrollment lighting to ID photo conditions; visible-light supplement |
| Embeddings mistaken for hashes | Document clearly: embeddings are sensitive biometric feature vectors, require access control and encryption at rest |
| Authority rejects proposal | Prototype demo first; offer opt-out/manual attendance fallback |
| Recognition failure with no re-posing allowed | Manual override + RFID/ID card fallback; voluntary re-enrollment station |
| Cannot prove improvement over existing system | Phase 6 comparison stage directly tests baseline vs. college system on same evaluation set |

---

## 10. Team Roles (Three-Person Team)

| Member | Responsibility |
|--------|---------------|
| **Member 1** | ML pipeline and recognition experiments (SCRFD, ArcFace, embedding, 1:N matching) |
| **Member 2** | Dataset, testing and performance evaluation (gallery/probe protocol, FPIR/FNIR/Rank-1, latency metrics, gallery-size scaling) |
| **Member 3** | Application, database, camera integration and documentation (admin UI, SQLite schema, attendance logs, pitch deck, privacy policy) |

All three members participate in final experiments and demonstration.

---

## 11. Immediate Next Steps

1. Confirm three-person role split above
2. Verify **LFW** download; create identity-disjoint development, calibration, and final-evaluation manifests
3. Build the immediate milestone as an **offline** prototype: LFW gallery → ArcFace embeddings → 1:N matching → calibrated Unknown rejection
4. Use one gallery image per known identity, remaining images as genuine probes, and identities absent from the gallery as unknown probes; save manifests and counts
5. Measure FPIR/FNIR, Rank-1, wrong-identification and unknown-rejection outcomes; tune the threshold on calibration data only, then freeze it for final evaluation
6. After the offline baseline, connect the live webcam and separately measure complete pipeline latency; do not infer this from the ~10 FPS detection observation
7. State facial-hair/multi-year appearance-change and liveness evidence gaps clearly in the authority pitch; do not promise they will be resolved without suitable authorized evaluation data
8. Freeze this version — move to implementation; do not keep revising indefinitely

---

## 12. File Structure (Suggested)

```
face_rec/
├── FACE_RECOGNITION_ATTENDANCE_PLAN.md   # This file (frozen)
├── prototype/
│   ├── detect_face.py        # SCRFD detection
│   ├── recognize_face.py     # ArcFace embedding + 1:N matching
│   ├── liveness.py           # Passive texture + motion (experimental); active fallback
│   ├── template_refresh.py   # Bounded adaptation (Phase B experimental only)
│   └── attendance_db.sqlite
├── dashboard/
│   └── app.py
├── docs/
│   ├── pitch_deck.md
│   └── privacy_policy.md
└── data/
    ├── lfw/                  # Primary public dataset for custom offline 1:N evaluation
    ├── celebA/               # Optional: attribute-controlled appearance testing
    ├── probes/               # LFW genuine/unknown probes; never included in gallery
    └── splits/                # Identity-disjoint development/calibration/final manifests
```

---

**Reminder:** Real student data (already-taken photos only, exactly 1 per student) is used **only after** the authority reviews the public-data prototype and grants appropriate access. No student is ever asked to take new photos or re-pose. LFW results are a limited custom offline 1:N evaluation, not proof of performance on hostel demographics, live webcam operation, liveness, or long-term appearance changes. Embeddings are sensitive biometric information — store and access them with appropriate security, not as if they were anonymous hashes. Passive liveness is experimental; do not claim spoof protection until tested.
