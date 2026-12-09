# Authority briefing · fixed-reference attendance

### 1. What has been demonstrated?
An offline 1:N prototype enrolls from one already-taken photo per identity, compares a probe against the gallery and can reject it. The only evaluation images were public LFW photos. No real student photos have been accessed. There is no forced re-enrollment or request for a student to re-pose.

### 2. What happened on held-out data?
At 250 attempted enrollments, 211 anchors were usable. Of 785 genuine probes, **584 were correctly accepted, 200 rejected, and 1 assigned the wrong enrolled identity**. Of 713 unknown probes, **712 were rejected and 1 falsely accepted**. Decisions used a threshold chosen on separate calibration identities. See [all gallery sizes, error counts and timings](baseline_results.md).

The largest source of missed attendance was acquisition: 72 genuine probes had no usable anchor, and 111 more had a usable anchor but no usable probe. Prioritize reducing those failures on development data while monitoring wrong IDs and unknown accepts. Do not optimize against this final split or silently swap in a better enrollment photo. An independent evaluation would be needed to validate a revised pipeline.

### 3. What does the operator see?
Demonstrate a public probe with `scripts/desk probe`, then open the [attendance desk](attendance_desk.png). A recognized result can be recorded once per gate/day. For an uncertain scan or failed enrollment, the operator can verify an ID/card independently and record the reason. An unrecognized student should not automatically be marked absent.

### 4. What has not been demonstrated?
LFW contains uncontrolled variation, not labeled before/after beard, haircut, glasses or multi-year pairs. It cannot establish performance for this hostel, live throughput, or spoof protection. There is no volunteer dataset. Some public identities may overlap the pretrained model's data. Results do not establish an improvement over the college system.

### 5. Hardware and data handling
Prototype incremental hardware estimate: **zero additional hardware purchase** if the existing entry laptop and ordinary webcam are reused. Staff time, secure storage/backups, lighting, optional reader and deployment support are not priced; obtain local quotes before budgeting. The offline run used an AMD Ryzen 7 7435HS, CPU inference with two intra-op threads. Measure the actual camera separately at the gate.

One protected embedding per successful enrollment. No raw student photos or webcam frames in the attendance database. Local access control, encrypted anchors, audit trail and a manual alternative are implemented. See the [privacy note](privacy_policy.md).

### 6. Decision requested
Review the public demonstration and its miss rate before deciding whether to authorize a limited pilot. Agree on permitted purpose, scope, access roles, retention, fallback staffing, and acceptable wrong-ID and missed-attendance costs. Access to existing enrollment photos alone does **not** provide genuine evaluation probes. No promise of a controlled appearance-change study can be made without suitable, independently authorized probes.

If approved, document the existing college detector, recognition model, preprocessing, alignment, gallery and thresholds. Evaluate both systems on the **same** authorized enrollment/probe set, counting acquisition failures, wrong IDs, unknown accepts and manual fallback. Keep the existing attendance record in parallel only if authorized. Do not use automation as the sole pilot record. Working-copy template adaptation remains deferred.
