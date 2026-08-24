"""Measure the selection penalty on the LookBench headline.

    python3 -m benchmark.lookbench_honest_headline

THE DEFECT. The published i2i headline is the best of 8 configurations, every
one of them scored on LookBench itself. When you pick the winner by looking at
the benchmark, part of the margin is whichever arm got luckiest.

THE PROTOCOL:
    select on the two `aigen` subsets     353 queries
    report on the two `real` subsets    1,992 queries
Same domain, disjoint queries. If the arm chosen on the selection slice is also
the best arm on the reported slice, the maximum-over-eight did not pick a lucky
arm and the penalty is zero.

The same protocol applied to a query-side test-time-augmentation experiment on
this benchmark turned a reported +0.94 into +0.00 -- see
lookbench_honest_tta.py. The test can fail; that is what makes a pass mean
something.

PROVENANCE. Five arms had per-subset scores on record. Two did not and were
re-measured with the evaluation harness in this repo UNCHANGED, so the new
numbers are commensurable with the old. The harness was validated first by
re-running an arm that already had recorded numbers, reproducing its
aigen_streetlook figure of 74.38 exactly on the full 58,275-image noise pool.

ONE ARM IS EXCLUDED AND IT IS NOT HIDDEN. MODA-FashionCLIP-Phase4F ranked 7th
of 8 and its checkpoint no longer exists, so it cannot be re-measured. Ranks 5
and 6 score 63.17 and 66.57 on the selection slice, so rank 7 sits some 14 to
18 points below the winner and cannot change the outcome.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "lookbench_honest_headline.json"

N = {"real_studio_flat": 1011, "aigen_studio": 193,
     "real_streetlook": 981, "aigen_streetlook": 160}
SELECT_ON = ("aigen_studio", "aigen_streetlook")      # 353
REPORT_ON = ("real_studio_flat", "real_streetlook")   # 1,992

GR_PRO_PUBLISHED = 67.38

# Historical experiment labels name the training corpus. The published models
# deliberately do not (the corpus is specified by shape and scale in
# REPRODUCE.md, not by name). New output uses the published names; the original
# key is kept in the JSON under "arm_key" so the record stays traceable.
#
# Note the two do not map the same way. The 66.52 single-model arm IS the
# published crossdomain checkpoint. The 67.68 ensemble is NOT a published
# artefact -- moda-fashion-distilled (67.63) is its distillation, a different
# model with a different number, so it is not relabelled as one.
DISPLAY_AS = {
    "MODA-SigLIP-DeepFashion2 + FashionCLIP ensemble":
        "MODA cross-domain + FashionCLIP (concat ensemble)",
    "MODA-SigLIP-DeepFashion2 (vision encoder fine-tuned)":
        "moda-fashion-crossdomain (single-model)",
    "MODA-SigLIP-Vision-FT (H&M contrastive)":
        "MODA vision-FT (catalogue contrastive)",
}
EXCLUDED = {"MODA-FashionCLIP-Phase4F (H&M multimodal FT)":
            "checkpoint lost; ranked 7/8; cannot be re-measured"}


def weighted(per: dict, subsets) -> float:
    return sum(per[s] * N[s] for s in subsets) / sum(N[s] for s in subsets)


def load_arms() -> dict:
    arms = {}
    p5 = json.load(open(ROOT / "results/lookbench/phase5_summary.json"))
    for e in p5["experiments_ranked"]:
        nm = e.get("name") or e.get("experiment")
        ps = e.get("per_subset") or e.get("subsets")
        if not ps:
            continue
        v = {k: (ps[k] if not isinstance(ps[k], dict) else ps[k].get("fine_r1"))
             for k in N if k in ps}
        if len(v) == 4:
            arms[nm] = {"per": v, "source": "on disk"}

    a7 = ROOT / "results" / "lookbench_a7"
    for f in sorted(a7.glob("*.json")) if a7.is_dir() else []:
        d = json.load(open(f))
        for _, block in (d.get("raw") or {}).items():
            for key, mres in block.items():
                if not isinstance(mres, dict):
                    continue
                # Two shapes in the wild: the baseline harness nests subsets
                # under a "subsets" key, the ensemble harness puts them at the
                # top level of its arm block. Accept either.
                subs = mres.get("subsets") if isinstance(
                    mres.get("subsets"), dict) else mres
                v = {k: subs[k]["fine_recall"]["recall@1"]
                     for k in N
                     if isinstance(subs.get(k), dict) and "fine_recall" in subs[k]}
                if len(v) == 4:
                    arms[f"{key} (re-measured {f.stem})"] = {"per": v,
                                                             "source": "re-measured"}
    return arms


def main() -> int:
    arms = load_arms()
    print(f"  arms available: {len(arms)}  (8 ranked originally, "
          f"{len(EXCLUDED)} excluded, see docstring)")
    for nm, why in EXCLUDED.items():
        print(f"    EXCLUDED  {nm[:46]}  — {why}")

    rows = []
    for nm, a in arms.items():
        rows.append({"arm": DISPLAY_AS.get(nm, nm), "arm_key": nm,
                     "dev_aigen": round(weighted(a["per"], SELECT_ON), 2),
                     "test_real": round(weighted(a["per"], REPORT_ON), 2),
                     "overall": round(weighted(a["per"], tuple(N)), 2),
                     "source": a["source"]})

    print(f"\n  {'arm':50s} {'dev(353)':>9s} {'TEST(1992)':>11s} {'overall':>8s}")
    for r in sorted(rows, key=lambda r: -r["dev_aigen"]):
        print(f"  {r['arm'][:50]:50s} {r['dev_aigen']:9.2f} "
              f"{r['test_real']:11.2f} {r['overall']:8.2f}")

    winner = max(rows, key=lambda r: r["dev_aigen"])
    argmax_test = max(rows, key=lambda r: r["test_real"])
    argmax_overall = max(rows, key=lambda r: r["overall"])
    ranked = sorted(rows, key=lambda r: -r["dev_aigen"])
    margin = round(ranked[0]["dev_aigen"] - ranked[1]["dev_aigen"], 2)

    print(f"\n  selected on dev        : {winner['arm'][:52]}")
    print(f"  its score on TEST      : {winner['test_real']:.2f}")
    print(f"  dev margin 1st-2nd     : {margin:+.2f}"
          + ("   <- BELOW NOISE: dev could not discriminate" if margin < 0.25 else ""))
    print(f"  argmax-on-test would be: {argmax_test['arm'][:40]} at "
          f"{argmax_test['test_real']:.2f}")
    print(f"  selection penalty      : "
          f"{argmax_test['test_real'] - winner['test_real']:+.2f}")
    print(f"\n  published headline (argmax on the full set): {argmax_overall['overall']:.2f}")
    print(f"  GR-Pro published                           : {GR_PRO_PUBLISHED}")
    print(f"  honest number (selected on dev, read on test): "
          f"{winner['test_real']:.2f}")

    out = {"protocol": "select on aigen (353), report on real (1,992)",
           "excluded": EXCLUDED, "rows": rows,
           "selected_arm": winner["arm"], "honest_test": winner["test_real"],
           "dev_margin_1st_2nd": margin, "dev_discriminates": margin >= 0.25,
           "argmax_on_test": argmax_test["arm"],
           "selection_penalty": round(argmax_test["test_real"]
                                      - winner["test_real"], 2),
           "published_headline_overall": argmax_overall["overall"],
           "gr_pro_published": GR_PRO_PUBLISHED}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
