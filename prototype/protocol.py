"""Reproducible custom LFW protocol; paths are relative to the identity directory."""
import csv
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path


DEFAULT_DATA = Path("LFW/lfw-deepfunneled/lfw-deepfunneled")
DEFAULT_RUN = Path("artifacts/baseline")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def save(path, value):
    """Publish a complete immutable artifact, refusing overwrite even on races."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text())


def make_manifest(root, sizes, unknown, seed):
    sizes = sorted(set(sizes))
    if not sizes or sizes[0] < 1 or unknown < 1:
        raise ValueError("Gallery sizes and unknown identity count must be positive")
    groups = {d.name: sorted(p.relative_to(root).as_posix() for p in d.glob("*.jpg"))
              for d in sorted(root.iterdir()) if d.is_dir()}
    groups = {k: v for k, v in groups.items() if v}
    inventory = root.parent.parent / "lfw_allnames.csv"
    if inventory.exists():
        with inventory.open() as f:
            expected = {row["name"]: int(row["images"]) for row in csv.DictReader(f)}
        if expected != {k: len(v) for k, v in groups.items()}:
            raise ValueError("Image inventory differs from lfw_allnames.csv")
    rng = random.Random(seed)
    multi = [k for k,v in groups.items() if len(v) >= 2]
    single = [k for k,v in groups.items() if len(v) == 1]
    rng.shuffle(multi)
    rng.shuffle(single)
    result = {"protocol": "custom LFW 1:N v1", "seed": seed, "sizes": sizes,
              "inventory": {"people": len(groups), "images": sum(map(len, groups.values()))},
              "partitions": {}, "sha256": {}}
    for i, part in enumerate(("development", "calibration", "final")):
        pool = multi[i::3]
        known = pool[:sizes[-1]]
        candidates = pool[sizes[-1]:] + single[i::3]
        if len(known) < sizes[-1] or len(candidates) < unknown:
            raise ValueError(f"Not enough disjoint identities for {part}")
        strangers = rng.sample(candidates, unknown)
        entries = []
        for person in known:
            images = list(groups[person])
            rng.shuffle(images)
            entries.append({"person": person, "gallery": images[0], "genuine": images[1:]})
        rows = {"known": entries, "unknown": {p: groups[p] for p in strangers}}
        result["partitions"][part] = rows
        for person in known + strangers:
            for image in groups[person]:
                checksum = digest((root/image).read_bytes())
                result["sha256"][image] = checksum
    # Prevent duplicate content from leaking across partitions or gallery/probe roles.
    hashes = result["sha256"].values()
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate image bytes in selected protocol; inspect source data")
    return result
