# Prototype data handling

**Scope.** This local research demo uses public LFW identities only. The supplied LFW folder is the offline source dataset, not an application photo store. There is no student enrollment upload or image capture archive.

| Location | Contents and access |
|---|---|
| `artifacts/baseline/` | Public-data experiment only: identity names, source paths and checksums, thresholds, similarity scores, timings and report counts. No saved feature vectors or copies of photos. |
| `runtime/attendance.sqlite` | Roster, authenticated-encrypted anchor blobs, gate settings, attendance and access/activity records. Names, times, methods, audit details and attendance are **not** encrypted by Fernet. The local database file is owner-only. |
| User config directory `lfw-attendance-demo/` | Owner-only Fernet key and local operator password. The local recognition process decrypts anchors in memory. Never publish the key with a database or include credentials in screenshots. |
| Process memory | Camera frames, aligned crops, probe vectors and decrypted gallery vectors are transient. The demo does not persist camera frames. Protect the host, swap, backups and operator account. |

Embeddings are sensitive biometric features, not anonymous hashes. The immutable gallery is created once; there is no automatic blending, refresh, or re-enrollment workflow. The demo logs gallery initialization and reads, dashboard views, attendance, duplicate/outside-hours attempts and operator fallbacks. This single-operator local audit is not tamper-proof against the OS/database owner. The dashboard binds to loopback; use a trusted local account. Do not expose the development server directly to a network.

**Fallback and correction.** An uncertain match can be retried or handled by an independent ID/card check. No photo is required for fallback. Do not include ID numbers or sensitive personal history in free-text reasons. Incorrect records must be reviewed by the responsible human operator; pilot correction/appeal procedures must be agreed before any real use.

**Retention and deletion.** Keep the public demo store only as long as needed for review. To retire it, stop camera and dashboard processes and remove the demo database, any SQLite sidecars, exports, backups, and its dedicated key/password files. Deleting the database does not delete the input LFW collection; manage that dataset separately. Deleting a key makes surviving encrypted anchors unusable but does not erase plaintext roster/attendance data. No automatic retention period is assumed.

**Before any student pilot.** Obtain authority and applicable consent/data-access approvals, define who can access records and how long they may be retained, secure the host/keys, and agree on manual attendance and correction. Use only the one authorized already-taken enrollment photo per person. Do not ask students to submit a new photo or re-pose. Do not transfer public-data performance, webcam, or liveness claims to students.
