#!/usr/bin/env python3
"""E11: narrow beam on short clips, wide beam on the rest, built from two stored eval JSONs.

    # dev sweep: beam 1 (or 2) below each threshold, beam 4 at or above it
    python3 -m unisign.hybrid_beam sweep --short results/conf/e11/eval_dev_ft42_b1.json \
        --long results/conf/e11/eval_dev_ft42_b4.json --clips data/clips_dev \
        --thresholds 1 1.5 2 2.5 3 --out results/conf/e11/sweep_dev_b1.json

    # one threshold -> an eval JSON in eval_openasl's format, ready for unisign.bootstrap_ci
    python3 -m unisign.hybrid_beam merge --short ..._b1.json --long ..._b4.json --clips data/clips \
        --threshold 2 --out results/conf/e11/eval_test_ft42_hyb_b1_lt2.json

Clip length is meta.json's duration_s (end - start of the OpenASL annotation). Decoding is per clip
at batch 1, so picking each clip's prediction from the run at its beam is the same text a run that
switches beam per clip would give.

Threshold rule, fixed before the dev numbers were seen: the LARGEST threshold whose dev BLEU-4 is
within 0.10 of all-beam-4 (a larger threshold moves more of the short, slow-RTF clips to the cheap
beam). Applied to the test split once.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from unisign.bootstrap_ci import bleu4  # noqa: E402

TOLERANCE = 0.10


def load(path):
    d = json.load(open(path))
    return d, {n: (r, p) for n, r, p in zip(d["names"], d["refs"], d["preds"])}


def durations(clips_dir, names):
    out = {}
    for n in names:
        m = os.path.join(clips_dir, n[:-4] if n.endswith(".mp4") else n, "meta.json")
        out[n] = float(json.load(open(m))["duration_s"])
    return out


def merge(short, long, dur, thr):
    names = sorted(long)
    if set(short) != set(long):
        raise SystemExit("the two evals scored different clips")
    rows = [(n, long[n][0], (short if dur[n] < thr else long)[n][1]) for n in names]
    return names, [r for _, r, _ in rows], [p for _, _, p in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sweep", "merge"])
    ap.add_argument("--short", required=True, help="eval JSON at the narrow beam")
    ap.add_argument("--long", required=True, help="eval JSON at beam 4")
    ap.add_argument("--clips", required=True, help="dir of <clip>/meta.json")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[1, 1.5, 2, 2.5, 3])
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    S, short = load(a.short)
    L, long = load(a.long)
    dur = durations(a.clips, long)
    refs = [long[n][0] for n in sorted(long)]
    b4 = bleu4(refs, [long[n][1] for n in sorted(long)])

    if a.mode == "sweep":
        rows = []
        for t in a.thresholds:
            _, r, p = merge(short, long, dur, t)
            n_short = sum(1 for d in dur.values() if d < t)
            changed = sum(1 for n in long if dur[n] < t and short[n][1] != long[n][1])
            rows.append({"threshold_s": t, "clips_below": n_short, "preds_changed": changed,
                         "bleu4": bleu4(r, p), "delta_vs_b4": bleu4(r, p) - b4})
        ok = [x for x in rows if x["delta_vs_b4"] >= -TOLERANCE]
        pick = max(ok, key=lambda x: x["threshold_s"])["threshold_s"] if ok else None
        out = {"short": a.short, "long": a.long, "n": len(long), "bleu4_all_b4": b4,
               "rule": f"largest threshold with delta_vs_b4 >= -{TOLERANCE}", "picked_threshold_s": pick,
               "rows": rows}
        print(f"all beam 4: BLEU-4 {b4:.2f} on {len(long)} clips")
        for x in rows:
            print(f"  < {x['threshold_s']:.1f} s: {x['clips_below']:4d} clips, {x['preds_changed']:3d} changed, "
                  f"BLEU-4 {x['bleu4']:.2f} ({x['delta_vs_b4']:+.2f})")
        print("picked:", pick)
    else:
        names, r, p = merge(short, long, dur, a.threshold)
        out = {"n": len(names), "bleu": {"bleu4": bleu4(r, p)}, "names": names, "refs": r, "preds": p,
               "config": {"short": a.short, "long": a.long, "threshold_s": a.threshold}}
        print(f"hybrid < {a.threshold} s: BLEU-4 {out['bleu']['bleu4']:.2f} vs all beam 4 {b4:.2f}")
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
