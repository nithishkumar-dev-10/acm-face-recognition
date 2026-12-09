"""Render the frozen final report as Markdown (no inference or threshold selection)."""
import argparse
from collections import Counter
from pathlib import Path

from .evaluate import outcomes
from .protocol import DEFAULT_RUN, fingerprint, load


def render(run):
    final, frozen, manifest = (load(run/f) for f in ("final.json", "frozen.json", "manifest.json"))
    if final["frozen_digest"] != fingerprint(frozen) or frozen["manifest"] != fingerprint(manifest):
        raise ValueError("Mismatched run artifacts")
    print("# Custom LFW 1:N evaluation\n")
    print(f"Seed {manifest['seed']}. Exactly one enrollment photo per selected known identity; "
          "no retries. Held-out identities were not used to choose thresholds. "
          "Failed enrollments and unusable probes remain in the denominators.\n")
    print("| Requested / usable anchors | Threshold | Genuine / unknown probes | FPIR | FNIR | "
          "Rank-1 | Known wrong | Unknown rejection |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for size,r in final["sizes"].items():
        m = r["metrics"]
        print(f"| {size} / {r['enrolled']} | {r['threshold']:.6f} | {m['genuine']} / {m['unknown']} | "
              f"{m['fpir']:.2%} | {m['fnir']:.2%} | {m['rank1']:.2%} | {m['known_wrong_rate']:.2%} | "
              f"{m['unknown_rejection_rate']:.2%} |")
    print("\n| Requested | Known correct / wrong / rejected | Unknown assigned / rejected | "
          "Unusable probes (either class) | Mean / p95 match time (ms) |")
    print("|---:|---:|---:|---:|---:|")
    for size,r in final["sizes"].items():
        m, t = r["metrics"], r["timing_ms"]["match_ms"]
        print(f"| {size} | {m['correct_accepted']} / {m['known_wrong']} / {m['known_rejected']} | "
              f"{m['unknown_accepted']} / {m['unknown_rejected']} | {r['unusable_probes']} | "
              f"{t['mean']:.3f} / {t['p95']:.3f} |")
    common = {e["person"] for e in manifest["partitions"]["final"]["known"][:min(manifest["sizes"])]}
    print("\n### Same probes across gallery sizes\n\nHolding the smallest gallery's genuine "
          "probe cohort and all unknown probes fixed gives a like-for-like scaling comparison. "
          "Each row uses its own calibration-frozen threshold.\n")
    print("| Requested | Genuine / unknown probes | Rank-1 | FNIR | FPIR |\n|---:|---:|---:|---:|---:|")
    for size,r in final["sizes"].items():
        m = outcomes([p for p in r["probes"] if not p["known"] or p["person"] in common], r["threshold"])
        print(f"| {size} | {m['genuine']} / {m['unknown']} | {m['rank1']:.2%} | "
              f"{m['fnir']:.2%} | {m['fpir']:.2%} |")
    largest = final["sizes"][str(max(manifest["sizes"]))]
    absent = {p.split("/")[0] for p in largest["failure_to_enroll"]}
    misses = Counter()
    for p in largest["probes"]:
        if not p["known"]:
            continue
        if p["person"] in absent:
            misses["no enrolled anchor"] += 1
        elif p["score"] is None:
            misses["unusable probe, anchor available"] += 1
        elif p["top1"] != p["person"] or p["score"] < largest["threshold"]:
            misses["wrong or rejected after matching"] += 1
    print("\n## Largest gallery: sources of genuine misses\n")
    for reason,n in misses.items():
        print(f"- {reason}: {n}")
    print("\nAcquisition failures across distinct final images (including gallery):",
          ", ".join(f"{k}: {v}" for k,v in final["failure_counts"].items())+".")
    print("\n## Offline CPU timings\n\n| Stage | Samples | Mean (ms) | p95 (ms) |\n|---|---:|---:|---:|")
    for k,t in final["offline_timing_ms"].items():
        print(f"| {k} | {t['n']} | {t['mean']:.2f} | {t['p95']:.2f} |")
    print(f"\nDetection only: {1000/final['offline_timing_ms']['detection_ms']['mean']:.1f} "
          "offline images/s. File-to-feature includes local file read, checksum, decoding and quality checks. "
          "Embedding and matching times cover only images reaching those stages. "
          "These are still-image timings, not measured webcam FPS or frame-to-result latency.")
    print("\n## Interpretation\n\nRank-1 is before rejection. FNIR includes both wrong IDs and genuine "
          "rejections. FPIR counts unknown probes assigned any enrolled identity. Quality failures "
          "reject unknowns too. Galleries are nested; genuine probe composition changes with size. "
          "These are empirical per-image rates, not guarantees or an official LFW score. "
          "LFW does not establish robustness to controlled facial-hair, haircut or multi-year changes, "
          "hostel demographics, or presentation attacks. Pretraining identity overlap is not ruled out.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT_RUN)
    render(p.parse_args().run)
