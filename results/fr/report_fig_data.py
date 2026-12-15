"""Data for Figs. 3 and 5 and the "Pose frames" column of Table I of the final report.
The .dat tables it writes were pasted into atisri_goyal_final_report.tex, so the .tex compiles alone.

Fig. 3: per-clip worst RTF against clip duration.

For each of the 100 timing clips, takes the maximum RTF over its 6 sentences
(3 repeats x 2 sessions) for three configurations, and writes pgfplots tables:
  report_figs/tail_baseline.dat     baseline, sessions 1-2, offline RTF
  report_figs/tail_final.dat        final, sessions 3-4, offline RTF
  report_figs/tail_final_live.dat   final, sessions 3-4, live-mode RTF (wait after signing ends)
Also prints the short-clip miss counts quoted in Sections V and VI.
Fig. 5: report_figs/dvfs_{serial,prefetch,live}.dat, mean busy GPU clock against pose-network P50.
Table I: pose frames per sentence (P50 / max over the 300 sentences of one session).

Run from the repo root:  python3 results/fr/report_fig_data.py
"""
import json, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report_figs")


def per_clip(arm, sessions, live=False):
    worst, dur = defaultdict(float), {}
    for s in sessions:
        d = json.load(open(os.path.join(HERE, f"session{s}", f"e2e_{arm}.json")))
        for r in d["runs"]:
            v = r["paced"]["rtf_after_end"] if live else r["rtf"]
            worst[r["clip"]] = max(worst[r["clip"]], v)
            dur[r["clip"]] = r["duration_s"]
    return sorted((dur[c], worst[c]) for c in worst)


def miss_stats(arm, sessions):
    short = miss_short = long_ = miss_long = 0
    for s in sessions:
        d = json.load(open(os.path.join(HERE, f"session{s}", f"e2e_{arm}.json")))
        for r in d["runs"]:
            if r["duration_s"] < 2.0:
                short += 1; miss_short += r["rtf"] > 1.0
            else:
                long_ += 1; miss_long += r["rtf"] > 1.0
    return short, miss_short, long_, miss_long


os.makedirs(OUT, exist_ok=True)
for name, arm, ss, live in [("baseline", "baseline", (1, 2), False),
                            ("final", "final", (3, 4), False),
                            ("final_live", "final_paced", (3, 4), True)]:
    pts = per_clip(arm, ss, live)
    with open(os.path.join(OUT, f"tail_{name}.dat"), "w") as f:
        f.write("dur rtf\n")
        for d, v in pts:
            f.write(f"{d:.3f} {v:.4f}\n")
    over = sum(v > 1.0 for _, v in pts)
    print(f"{name:11s} clips={len(pts)} clips_with_any_sentence_over_1.00x={over}")

for arm, ss in [("baseline", (1, 2)), ("final", (3, 4))]:
    s, ms, l, ml = miss_stats(arm, ss)
    print(f"{arm:9s} <2 s: {ms}/{s} sentences over 1.00x   >=2 s: {ml}/{l}")

# Fig. 5: mean busy GPU clock against pose-network P50 per inference, one point per
# FP16 configuration and session. Groups: serial (no prefetch), prefetch (S6), live (S6 + paced).
import glob
groups = {"serial": [], "prefetch": [], "live": []}
for f in sorted(glob.glob(os.path.join(HERE, "session*", "e2e_*.json"))):
    arm = os.path.basename(f)[4:-5]
    if arm.startswith("fp32"):
        continue  # FP32 engine: different precision, reported in the text
    d = json.load(open(f))
    mhz = d["power"]["aux_avg"]["gpu_MHz"]
    ms = d["summary"]["distribution"]["trt_ms_per_inference"]["p50"]
    g = "live" if arm == "final_paced" else "prefetch" if arm in ("final", "lf_f24_pf") else "serial"
    groups[g].append((mhz, ms))
for g, pts in groups.items():
    with open(os.path.join(OUT, f"dvfs_{g}.dat"), "w") as fh:
        fh.write("mhz ms\n")
        for m, t in pts:
            fh.write(f"{m:.1f} {t:.3f}\n")
    print(f"dvfs {g:8s} n={len(pts)} MHz {min(p[0] for p in pts):.0f}-{max(p[0] for p in pts):.0f} "
          f"ms {min(p[1] for p in pts):.2f}-{max(p[1] for p in pts):.2f}")

# Table I, "Pose frames": frames sent to the pose engine per sentence, session 1 (3 for the final row).
import statistics
for label, sess, arm in [("Baseline", 1, "baseline"), ("S1", 1, "lf_s1"), ("S3", 1, "lf_f24"),
                         ("S4", 1, "ft42_f24"), ("S5", 1, "lf_f24_cap"), ("S6 final", 3, "final")]:
    runs = json.load(open(os.path.join(HERE, f"session{sess}", f"e2e_{arm}.json")))["runs"]
    n = [r["frames_in"] for r in runs]
    print(f"table1 {label:9s} pose frames P50 {statistics.median(n):g} max {max(n)}")
