#!/usr/bin/env python3
"""Macros and a table for Stage 0 at the site against Stage 0 in the homogeneous domain (12 Nov 2026).

Source: s0x.json of the tracker export (hex/tracker_export.py). Each row pairs one run that starts from a Stage 0
trained in the water of the site (flat seabed at the site depth) with the run of the same site and seed that starts
from the Stage 0 of the homogeneous 3900 m domain (fields ref_*).

Writes numbers_s0x.tex (prefix \\sx, flags \\ifsx...) and table_s0x_pretrain.tex into the paper directory, a snapshot
of the export next to the other tracker snapshots, and output/s0x_numbers.json. Steps are in millions.

Usage: python3 experiments/paper_c/s0x_macros.py [--paper <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "figures"))
import cur5_live as L  # noqa: E402
from cur5_macros import PAPER, SITE_NAME, SITE_ORDER, SITE_PROSE, listing, msteps, pct, rng, word  # noqa: E402

SEEDS = L.PERSITE_SEEDS
SNAP = L.SNAP / "s0x.json"


def load(snapshot: bool = True) -> dict:
    """{(part, site, seed): row}; the export is copied to the snapshot directory first."""
    if snapshot:
        text = (L.EXPORT / "s0x.json").read_text()
        json.loads(text)
        tmp = SNAP.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(SNAP)
    d = json.loads(SNAP.read_text())
    return {(r["part"], r["site"], r["seed"]): r for r in d["rows"]} | {"generated_at": d["generated_at"]}


def pairs(R: dict, part: str, site: str) -> list:
    """[(steps to the threshold or None, final success, finished)] for the site start and the homogeneous start."""
    out = []
    for s in SEEDS:
        r = R[(part, site, s)]
        out.append(((r["threshold_at_m"], r["success"], r["state"] == "finished"),
                    (r["ref_threshold_at_m"], r["ref_success"], r["ref_state"] == "finished")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", type=Path, default=PAPER)
    ap.add_argument("--no-snapshot", action="store_true")
    a = ap.parse_args()
    R = load(not a.no_snapshot)
    M, F = {}, {}

    zero = {site: pairs(R, "s0", site) for site in SITE_ORDER}
    one = {site: pairs(R, "s1", site) for site in SITE_ORDER}
    if not all(p[0][2] and p[1][2] for d in (zero, one) for ps in d.values() for p in ps):
        raise SystemExit("s0x: a Stage 0 or Stage 1 run of the comparison is not finished; the text assumes all are")
    if not all(p[0][0] and p[1][0] for ps in zero.values() for p in ps):
        raise SystemExit("s0x: a Stage 0 run without the threshold; the text assumes all reached it")

    # ---- Stage 0 --------------------------------------------------------------------------------------------------
    zs = [p[0][0] for ps in zero.values() for p in ps]
    zc = [p[1][0] for p in zero["atl3"]]  # the same three homogeneous runs are the reference at every site
    M["sxSeeds"] = word(len(SEEDS))
    M["sxRuns"] = str(len(zs))
    M["sxZeroSite"], M["sxZeroCommon"] = rng(zs, msteps), rng(zc, msteps)
    M["sxZeroMoreN"] = str(sum(p[0][0] > p[1][0] for ps in zero.values() for p in ps))
    M["sxZeroEqualN"] = word(sum(p[0][0] == p[1][0] for ps in zero.values() for p in ps))
    F["sxZeroNeverFewer"] = all(p[0][0] >= p[1][0] for ps in zero.values() for p in ps)

    # ---- Stage 1 --------------------------------------------------------------------------------------------------
    both = [s for s in SITE_ORDER if all(p[0][0] and p[1][0] for p in one[s])]
    none = [s for s in SITE_ORDER if not any(p[0][0] or p[1][0] for p in one[s])]
    mixed = [s for s in SITE_ORDER if s not in both and s not in none]
    for site, stem in (("celtic_sea", "Celtic"), ("atl3", "Atl")):
        M[f"sx{stem}Site"] = rng([p[0][0] for p in one[site]], msteps)
        M[f"sx{stem}Common"] = rng([p[1][0] for p in one[site]], msteps)
    F["sxCelticFewer"] = "celtic_sea" in both and all(p[0][0] < p[1][0] for p in one["celtic_sea"])
    rest = [s for s in both if s != "celtic_sea"]
    rp = [p for s in rest for p in one[s]]
    M["sxRestN"], M["sxRestList"] = word(len(rest)), listing(SITE_PROSE[s] for s in rest)
    M["sxRestPairs"] = str(len(rp))
    M["sxRestFewerN"] = word(sum(p[0][0] < p[1][0] for p in rp))
    M["sxRestEqualN"] = word(sum(p[0][0] == p[1][0] for p in rp))
    M["sxRestMoreN"] = word(sum(p[0][0] > p[1][0] for p in rp))
    M["sxRestSite"], M["sxRestCommon"] = rng([p[0][0] for p in rp], msteps), rng([p[1][0] for p in rp], msteps)
    M["sxNoneN"], M["sxNoneList"] = word(len(none)), listing(SITE_PROSE[s] for s in none) if none else "no site"
    np_ = [p for s in none for p in one[s]]
    M["sxNoneSiteFinal"] = rng([100 * p[0][1] for p in np_]) if np_ else "0"
    M["sxNoneCommonFinal"] = rng([100 * p[1][1] for p in np_]) if np_ else "0"
    M["sxMixedList"] = listing(SITE_PROSE[s] for s in mixed) if mixed else "no site"
    M["sxMixedSiteN"] = word(sum(bool(p[0][0]) for s in mixed for p in one[s]))
    M["sxMixedCommonN"] = word(sum(bool(p[1][0]) for s in mixed for p in one[s]))
    F["sxMixedOne"] = len(mixed) == 1 and M["sxMixedSiteN"] == M["sxMixedCommonN"]
    F["sxNone"] = bool(none)

    # ---- Stage 3 at the site (interim) ------------------------------------------------------------------------------
    s3 = [R[("s3", site, s)] for site in SITE_ORDER for s in SEEDS if ("s3", site, s) in R]
    thr = [r for r in s3 if r["threshold_at_m"]]
    M["sxThreeRuns"], M["sxThreeAtThresholdN"] = str(len(s3)), word(len(thr))
    M["sxThreeToThreshold"] = rng([r["threshold_at_m"] for r in thr], msteps) if thr else "0"
    M["sxThreeSitesN"] = word(len({r["site"] for r in thr}))
    F["sxThreeSome"] = bool(thr)
    F["sxThreeInterim"] = any(r["state"] != "finished" for r in s3)

    # Latest evaluation of each single-site run; the nine-site mean of a seed is the success of the nine site-specific
    # policies of that seed with every episode assigned to the correct site.
    shallow = ("north_sea", "yellow_sea", "persian_gulf")
    ok = True
    for part, stem in (("s3", "Three"), ("s4b", "FourB")):
        rows = {(site, s): R.get((part, site, s)) for site in SITE_ORDER for s in SEEDS}
        if not all(r and r["success"] is not None for r in rows.values()):
            ok = False
            continue
        sh = [r for (site, _), r in rows.items() if site in shallow]
        ac = [r for (site, _), r in rows.items() if site not in shallow]
        M[f"sx{stem}AcousticLatest"] = rng([100 * r["success"] for r in ac])
        M[f"sx{stem}ShallowLatest"] = rng([100 * r["success"] for r in sh])
        M[f"sx{stem}ShallowSteps"] = rng([r["steps_m"] for r in sh], msteps)
        M[f"sx{stem}NineMean"] = rng([100 * sum(rows[(site, s)]["success"] for site in SITE_ORDER) / len(SITE_ORDER) for s in SEEDS])
        F[f"sx{stem}Split"] = min(r["success"] for r in ac) > max(r["success"] for r in sh)
    F["sxLaterEvals"] = ok
    if not ok:
        for stem in ("Three", "FourB"):
            for k in ("AcousticLatest", "ShallowLatest", "ShallowSteps", "NineMean"):
                M.setdefault(f"sx{stem}{k}", "n/a")
            F.setdefault(f"sx{stem}Split", False)

    lines = ["% Generated by experiments/paper_c/s0x_macros.py; do not edit by hand.",
             f"% Stage 0 at the site against Stage 0 in the homogeneous domain, tracker export {R['generated_at']}."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(M.items())]
    lines += [f"\\newif\\if{k}\\{k}{'true' if v else 'false'}" for k, v in sorted(F.items())]
    (a.paper / "numbers_s0x.tex").write_text("\n".join(lines) + "\n")

    def cell(ps, k):
        return " / ".join(msteps(p[k][0]) if p[k][0] else f"\\textit{{{pct(100 * p[k][1])}\\,\\%}}" for p in ps)

    t = ["% Generated by experiments/paper_c/s0x_macros.py; do not edit by hand.",
         "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
         " & Stage~0 & \\multicolumn{2}{c}{Stage~1 at the site, after Stage~0 in} \\\\", "\\cmidrule(l){3-4}",
         "Site & in the site water & the site water & the homogeneous domain \\\\", "\\midrule"]
    for site in SITE_ORDER:
        t.append(" & ".join([SITE_NAME[site], cell(zero[site], 0), cell(one[site], 0), cell(one[site], 1)]) + " \\\\")
    t += ["\\midrule", f"Homogeneous 3900\\,m domain & {cell(zero['atl3'], 1)} & & \\\\", "\\bottomrule", "\\end{tabular}"]
    (a.paper / "table_s0x_pretrain.tex").write_text("\n".join(t) + "\n")

    out = HERE / "output" / "s0x_numbers.json"
    out.write_text(json.dumps({"generated_at": R["generated_at"], "macros": M, "flags": F,
                               "stage0": {s: zero[s] for s in SITE_ORDER}, "stage1": {s: one[s] for s in SITE_ORDER}}, indent=1) + "\n")
    for k, v in sorted(M.items()):
        print(f"  \\{k:24s} {v}")
    print("  flags:", ", ".join(f"{k}={'T' if v else 'F'}" for k, v in sorted(F.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
