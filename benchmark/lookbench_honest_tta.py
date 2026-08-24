"""Query-side TTA on LookBench, selected OFF the reported set.

    python3 -m benchmark.lookbench_honest_tta

THE DEFECT THIS FIXES. We measured 9 query-view combinations on
LookBench and reported the argmax (+0.94).  Selection and reporting used one set, so
the margin is not quotable -- it is partly the maximum of noise.

THE PROTOCOL, pre-registered before the experiment was run:
  select on the two `aigen` subsets   353 queries
  report on the two `real` subsets  1,992 queries
Same domain, disjoint queries. Pure re-scoring of numbers already on disk --
no GPU, no re-embedding, no new compute.

This is deliberately a WEAKER claim than 68.53. That is the point: 68.53 was
chosen by looking at the answer.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "lookbench_query_tta.json"
OUT = ROOT / "results" / "lookbench_honest_tta.json"

N = {"real_studio_flat": 1011, "real_streetlook": 981,
     "aigen_studio": 193, "aigen_streetlook": 160}
SELECT_ON = ("aigen_studio", "aigen_streetlook")      # 353
REPORT_ON = ("real_studio_flat", "real_streetlook")   # 1,992
BASELINE = "baseline_full"


def weighted(per: dict, subsets) -> float:
    num = sum(per[s] * N[s] for s in subsets)
    return num / sum(N[s] for s in subsets)


def main() -> int:
    raw = json.load(open(SRC))
    arms = {k: v for k, v in raw.items() if isinstance(v, dict) and "per_subset" in v}

    # Sanity: our weighting must reproduce the recorded overall.
    for k, v in arms.items():
        got = weighted(v["per_subset"], tuple(N))
        assert abs(got - v["overall"]) < 0.02, f"{k}: {got:.2f} vs {v['overall']}"
    print(f"  weighting reproduces all {len(arms)} recorded overalls (max err <0.02)")

    rows = []
    for k, v in arms.items():
        rows.append({"arm": k,
                     "dev_aigen": round(weighted(v["per_subset"], SELECT_ON), 2),
                     "test_real": round(weighted(v["per_subset"], REPORT_ON), 2),
                     "overall_do_not_select_on_this": v["overall"]})

    # SELECT: argmax on dev only. The test column is not consulted.
    cands = [r for r in rows if r["arm"] != BASELINE]
    winner = max(cands, key=lambda r: r["dev_aigen"])
    base = next(r for r in rows if r["arm"] == BASELINE)
    delta = round(winner["test_real"] - base["test_real"], 2)

    print(f"\n  {'arm':26s} {'dev(aigen,353)':>15s} {'TEST(real,1992)':>16s}")
    for r in sorted(rows, key=lambda r: -r["dev_aigen"]):
        mark = " <- selected" if r["arm"] == winner["arm"] else \
               " (baseline)" if r["arm"] == BASELINE else ""
        print(f"  {r['arm']:26s} {r['dev_aigen']:15.2f} {r['test_real']:16.2f}{mark}")

    # How decisively did dev actually choose? A margin near zero means the dev
    # set could not discriminate, and the "selection" is a coin toss.
    ranked = sorted(cands, key=lambda r: -r["dev_aigen"])
    margin = round(ranked[0]["dev_aigen"] - ranked[1]["dev_aigen"], 2)
    argmax_on_test = max(rows, key=lambda r: r["test_real"])
    print(f"\n  selected on dev      : {winner['arm']}")
    print(f"  baseline on test     : {base['test_real']:.2f}")
    print(f"  selected on test     : {winner['test_real']:.2f}")
    print(f"  HONEST DELTA         : {delta:+.2f}")
    print(f"  dev margin 1st-2nd   : {margin:+.2f}"
          + ("   <- BELOW NOISE: dev could not discriminate" if margin < 0.25 else ""))
    print(f"  (argmax-on-test would have been {argmax_on_test['arm']} at "
          f"{argmax_on_test['test_real']:.2f} -- that is the number we are NOT "
          f"entitled to)")

    out = {"protocol": "select on aigen (353), report on real (1,992); "
                       "pre-registered",
           "selected_arm": winner["arm"],
           "baseline_real": base["test_real"],
           "selected_real": winner["test_real"],
           "honest_delta": delta,
           "argmax_on_test_arm": argmax_on_test["arm"],
           "argmax_on_test_value": argmax_on_test["test_real"],
           "selection_penalty": round(argmax_on_test["test_real"]
                                      - winner["test_real"], 2),
           "dev_margin_1st_2nd": margin,
           "dev_discriminates": margin >= 0.25,
           "rows": rows}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\n  wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
