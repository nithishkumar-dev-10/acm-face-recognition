"""Run: python -m prototype.evaluate {split,develop,calibrate,final}."""
import argparse
from collections import Counter, defaultdict
from time import perf_counter
from pathlib import Path

import cv2
import numpy as np

from .protocol import DEFAULT_DATA, DEFAULT_RUN, digest, fingerprint, load, make_manifest, save
from .vision import DEFAULT_MODELS, Pipeline, Unusable, nearest, timing


def read_image(root, rel, manifest):
    data = (root / rel).read_bytes()
    if digest(data) != manifest["sha256"][rel]:
        raise ValueError(f"Image changed after split: {rel}")
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def outcomes(rows, threshold):
    known = [r for r in rows if r["known"]]
    unknown = [r for r in rows if not r["known"]]
    def accepted(r):
        return r["score"] is not None and r["score"] >= threshold
    correct = sum(accepted(r) and r["top1"] == r["person"] for r in known)
    wrong = sum(accepted(r) and r["top1"] != r["person"] for r in known)
    rank1 = sum(r["top1"] == r["person"] for r in known)
    fp = sum(accepted(r) for r in unknown)
    k, u = len(known), len(unknown)
    return {"genuine": k, "unknown": u, "correct_accepted": correct, "known_wrong": wrong,
            "known_rejected": k-correct-wrong, "rank1_correct": rank1, "unknown_accepted": fp,
            "unknown_rejected": u-fp, "fpir": fp/u, "fnir": (k-correct)/k, "rank1": rank1/k,
            "known_wrong_rate": wrong/k, "unknown_rejection_rate": (u-fp)/u}


def calibrate(rows):
    """Minimize (FNIR + FPIR)/2; prefer fewer false accepts, then higher threshold."""
    k = sum(r["known"] for r in rows)
    u = len(rows)-k
    grouped = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["score"] is not None:
            delta = grouped[r["score"]]
            delta[0] += r["known"] and r["top1"] == r["person"]
            delta[1] += not r["known"]
    if not grouped or not k or not u:
        raise ValueError("Calibration requires valid scores and both probe classes")
    best = (k*u, 0)
    threshold = float(np.nextafter(1., 2.))  # valid reject-all operating point
    correct = fp = 0
    for score, (hits, false) in sorted(grouped.items(), reverse=True):
        correct += hits
        fp += false
        cost = ((k-correct)*u + fp*k, fp)
        if cost < best:
            best, threshold = cost, score
    return threshold


def evaluate(root, manifest, part, pipeline, frozen=None):
    partition = manifest["partitions"][part]
    cache, failures, latencies = {}, {}, {}
    def vector(path):
        if path not in cache:
            start = perf_counter()
            try:
                cache[path] = pipeline.extract(read_image(root, path, manifest))[0]
            except Unusable as e:
                cache[path] = None
                failures[path] = str(e)
            latencies[path] = (perf_counter()-start)*1000
        return cache[path]

    report = {"partition": part, "manifest": fingerprint(manifest), "profile": pipeline.profile,
              "sizes": {}}
    for size in manifest["sizes"]:
        entries = partition["known"][:size]
        ids, anchors = [], []
        for e in entries:
            v = vector(e["gallery"])
            if v is not None:
                ids.append(e["person"])
                anchors.append(v)
        if not anchors:
            raise ValueError("Empty gallery after detection/quality checks")
        matrix = np.stack(anchors)
        probes = [(True, e["person"], p) for e in entries for p in e["genuine"]]
        probes += [(False, person, p) for person, images in partition["unknown"].items() for p in images]
        rows, match_ms = [], []
        for known, person, path in probes:
            v = vector(path)
            top = score = None
            if v is not None:
                t = perf_counter()
                index, score = nearest(matrix, v)
                match_ms.append(1000*(perf_counter()-t))
                top = ids[index]
            rows.append({"known": known, "person": person, "image": path, "top1": top, "score": score})
        threshold = frozen["thresholds"][str(size)] if frozen else (
            calibrate(rows) if part == "calibration" else None)
        item = {"requested_gallery": size, "enrolled": len(ids), "threshold": threshold,
                "failure_to_enroll": [e["gallery"] for e in entries if e["person"] not in ids],
                "unusable_probes": sum(r["score"] is None for r in rows),
                "timing_ms": timing({"match_ms": match_ms}), "probes": rows}
        if threshold is not None:
            item["metrics"] = outcomes(rows, threshold)
        report["sizes"][str(size)] = item
    report.update(failures=failures, failure_counts=dict(Counter(failures.values())),
                  offline_timing_ms=timing({**pipeline.times, "file_to_feature_ms": list(latencies.values())}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["split", "develop", "calibrate", "final"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--sizes", nargs="+", type=int, default=[25, 100, 250])
    parser.add_argument("--unknown", type=int, default=400, help="unknown identities per partition")
    parser.add_argument("--seed", type=int, default=74219)
    args = parser.parse_args()
    run = args.run
    if args.stage == "split":
        m = make_manifest(args.data, args.sizes, args.unknown, args.seed)
        save(run/"manifest.json", m)
        print("Verified dataset:", m["inventory"], "Manifest:", run/"manifest.json")
        return
    part = {"develop": "development", "calibrate": "calibration", "final": "final"}[args.stage]
    dest = run/f"{part}.json"
    if dest.exists():
        parser.exit(1, f"Already completed: {dest}\n")
    manifest = load(run/"manifest.json")
    pipeline = Pipeline(args.models)
    frozen = None
    if part == "final":
        frozen = load(run/"frozen.json")
        if frozen["manifest"] != fingerprint(manifest) or frozen["profile"] != pipeline.profile:
            raise ValueError("Calibration manifest/model mismatch")
    report = evaluate(args.data, manifest, part, pipeline, frozen)
    if part == "calibration":
        save(run/"frozen.json", {"manifest": report["manifest"], "profile": report["profile"],
             "objective": "minimum FNIR+FPIR; ties: lower FPIR then higher threshold",
             "thresholds": {k: v["threshold"] for k,v in report["sizes"].items()}})
    if frozen:
        report["frozen_digest"] = fingerprint(frozen)
    save(dest, report)
    for size, item in report["sizes"].items():
        print(part, size, "enrolled", item["enrolled"], item.get("metrics", {}))


if __name__ == "__main__":
    main()
