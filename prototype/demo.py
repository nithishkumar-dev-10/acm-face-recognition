"""Create the public gallery, identify a file or run a timed camera demonstration."""
import argparse
import getpass
import json
from collections import Counter, defaultdict
from datetime import time
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import cv2

from .evaluate import read_image
from .protocol import DEFAULT_DATA, DEFAULT_RUN, fingerprint, load
from .storage import DEFAULT_DB, create_store, key, mark, open_gallery
from .vision import DEFAULT_MODELS, Pipeline, Unusable, nearest, timing


def initialize(args, pipeline, actor):
    manifest, frozen = (load(args.run/f) for f in ("manifest.json", "frozen.json"))
    if frozen["manifest"] != fingerprint(manifest) or frozen["profile"] != pipeline.profile:
        raise ValueError("Calibration does not match manifest/model")
    # Use exactly the public final gallery for this size, never an alternate enrollment photo.
    threshold = frozen["thresholds"].get(str(args.size))
    if threshold is None:
        raise ValueError("Size has no frozen calibration threshold")
    if args.grace < 0 or not args.gate.strip():
        raise ValueError("Invalid grace period or gate")
    ZoneInfo(args.zone)
    for s in (args.opens, args.closes):
        if time.fromisoformat(s).tzinfo:
            raise ValueError("Gate times must be local wall-clock times")
    cfg = {k: frozen[k] for k in ("manifest", "profile")}
    cfg.update(size=args.size, threshold=threshold, frozen_digest=fingerprint(frozen),
               rules={"gate": args.gate, "zone": args.zone, "opens": args.opens,
                      "closes": args.closes, "grace_minutes": args.grace})
    entries = []
    cipher = key()
    for e in manifest["partitions"]["final"]["known"][:args.size]:
        img = read_image(args.data, e["gallery"], manifest)
        try:
            v, _ = pipeline.extract(img)
        except Unusable:
            v = None
        entries.append((e["person"], v))
    count = sum(v is not None for _, v in entries)
    if not count:
        raise ValueError("Entire gallery failed enrollment")
    create_store(args.db, cfg, entries, cipher, actor)
    print(f"{count}/{len(entries)} anchors; manual fallback available for the full roster.")


def identify(pipeline, image, gallery, times):
    cfg, people, matrix = gallery
    try:
        vector, _ = pipeline.extract(image)
    except Unusable as e:
        return None, str(e)
    t = perf_counter()
    idx, score = nearest(matrix, vector)
    times["matching_ms"].append((perf_counter()-t)*1000)
    return (people[idx], "recognized") if score >= cfg["threshold"] else (None, "unknown")


def demo(args, pipeline, actor):
    gallery = open_gallery(args.db, key(), actor, pipeline.profile)
    times, counts = defaultdict(list), Counter()
    if args.command == "probe":
        person, outcome = identify(pipeline, cv2.imread(str(args.image)), gallery, times)
        print(person or "Manual ID / RFID fallback:", outcome)
        if person and args.record:
            print(mark(args.db, person, "face", actor))
        return
    if args.frames < 1:
        raise ValueError("--frames must be positive")
    cap = cv2.VideoCapture(args.device)
    seen = set()
    try:
        if not cap.isOpened():
            raise ValueError("Camera unavailable; no live measurements collected")
        for _ in range(args.frames):
            start = perf_counter()
            ok, img = cap.read()
            if not ok:
                raise ValueError("Camera frame read failed")
            person, outcome = identify(pipeline, img, gallery, times)
            times["camera_read_to_result_ms"].append((perf_counter()-start)*1000)
            counts[outcome] += 1
            label = person or f"{outcome}: use manual ID / RFID"
            if person and args.record and person not in seen:
                result = mark(args.db, person, "face", actor)
                if result != "outside_hours":
                    seen.add(person)
                print(person, result)
            if args.preview:
                cv2.putText(img, label, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 220, 255), 2)
                cv2.imshow("Public attendance demo (q to stop)", img)
                if cv2.waitKey(1) & 255 == ord("q"):
                    break
    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()
    summary = timing({**pipeline.times, **times})
    print(json.dumps({"source": "webcam", "outcomes": counts, "timing_ms": summary,
                      "detection_only_fps": 1000/summary["detection_ms"]["mean"]}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", default=DEFAULT_DB, type=Path)
    p.add_argument("--models", default=DEFAULT_MODELS, type=Path)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="initialize encrypted demo gallery from public final gallery")
    init.add_argument("--run", default=DEFAULT_RUN, type=Path)
    init.add_argument("--data", default=DEFAULT_DATA, type=Path)
    init.add_argument("--size", type=int, default=25)
    init.add_argument("--gate", default="demo_gate")
    init.add_argument("--zone", default="UTC")
    init.add_argument("--opens", default="00:00")
    init.add_argument("--closes", default="00:00")
    init.add_argument("--grace", type=int, default=1440)
    probe = sub.add_parser("probe")
    probe.add_argument("image", type=Path)
    cam = sub.add_parser("camera")
    cam.add_argument("--frames", type=int, default=100)
    cam.add_argument("--device", type=int, default=0)
    cam.add_argument("--preview", action="store_true")
    for parser in (cam, probe):
        parser.add_argument("--record", action="store_true", help="write recognized public demo attendance")
    args = p.parse_args()
    pipeline = Pipeline(args.models)
    actor = "local:"+getpass.getuser()
    if args.command == "init":
        initialize(args, pipeline, actor)
    else:
        demo(args, pipeline, actor)


if __name__ == "__main__":
    main()
