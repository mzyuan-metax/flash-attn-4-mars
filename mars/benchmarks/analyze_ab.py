#!/usr/bin/env python
"""Aggregate FA4 A/B sweep jsonl rounds into report tables.

Usage: python analyze_ab.py <sweep_dir> [--rounds 2]
Prints per-config grid means/bests, per-shape before/after vs the 'base'
config, and headline-shape rows. Median across rounds per config.
"""
import argparse, glob, json, os, re, statistics, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()

    runs = {}
    for f in sorted(glob.glob(os.path.join(a.sweep_dir, "r*_*.jsonl"))):
        base = os.path.basename(f)
        # r<N>_<name>.jsonl
        m = re.match(r"(r\d+)_(.+)\.jsonl$", base)
        if not m:
            continue
        rname, name = m.group(1), m.group(2)
        rows = [json.loads(l) for l in open(f)]
        runs.setdefault(name, {}).setdefault(rname, []).extend(rows)

    # per-config summary (median over rounds)
    print(f"{'config':22s} {'n':>3s} {'mean':>7s} {'best':>7s} {'d64mean':>8s} "
          f"{'d128mean':>9s}  rounds")
    summaries = {}
    for name, rounds in sorted(runs.items()):
        allrows = [r for rs in rounds.values() for r in rs]
        grid = [r["tf"] for r in allrows]
        d64 = [r["tf"] for r in allrows if r["D"] == 64]
        d128 = [r["tf"] for r in allrows if r["D"] == 128]
        head = [r for r in allrows if r["shape"].startswith("head")]
        summaries[name] = allrows
        print(f"{name:22s} {len(allrows):3d} {statistics.mean(grid):7.2f} "
              f"{max(grid):7.2f} "
              f"{statistics.mean(d64) if d64 else float('nan'):8.2f} "
              f"{statistics.mean(d128) if d128 else float('nan'):9.2f}  "
              f"{sorted(rounds.keys())}")

    # per-shape vs base (median over rounds per shape)
    if "base" in summaries:
        print("\nper-shape vs base (median TFLOPS over rounds):")
        shapes = sorted({r["shape"] for r in summaries["base"]})
        for name, rows in sorted(summaries.items()):
            if name == "base":
                continue
            byshape = {}
            for r in rows:
                byshape.setdefault(r["shape"], []).append(r["tf"])
            parts = []
            for s in shapes:
                if s in byshape:
                    b = [r["tf"] for r in summaries["base"] if r["shape"] == s]
                    if b:
                        med = statistics.median(byshape[s])
                        bmed = statistics.median(b)
                        parts.append(f"{s}:{med:.1f}({med/bmed:.2f}x)")
            print(f"  {name:22s} " + " ".join(parts))

    # headline shapes
    print("\nheadline shapes (B1 H8 S4096):")
    for name, rows in sorted(summaries.items()):
        hs = {}
        for r in rows:
            if r["shape"].startswith("head"):
                hs.setdefault(r["shape"], []).append(r["tf"])
        if hs:
            print(f"  {name:22s} " + " ".join(
                f"{k.replace('head_','')}={statistics.median(v):.2f}"
                for k, v in sorted(hs.items())))


if __name__ == "__main__":
    main()