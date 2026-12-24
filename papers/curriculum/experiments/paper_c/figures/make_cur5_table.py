"""Results table of the multi-stage curriculum (Paper C, main text, Section VII; layout of 5 Nov 2026).

Writes the tabular BODY (rows ending in \\, no header) to PaperC_CurriculumSimToReal/table_cur5_results.tex, to be
input inside a table whose header main.tex holds; the header assumed is written as a comment at the top of the file.
Input it without braces, "\\input table_cur5_results.tex" (the TeX primitive): LaTeX's \\input{...} runs its file hooks
after the file, which opens a new table row, so a \\bottomrule after it fails with "Misplaced \\noalign" (TeX Live 2024,
LaTeX 2023-11-01; tested 5 Nov 2026).
Rows are grouped by stage (\\addlinespace between groups, \\midrule before the patterns). One row per arm (S1, S1d, S2, S2d, S3, S3f2d, S3d, S4a, S4b) and classical pattern; columns:
  Steps to promotion (M)  IQM over seeds of the cumulative steps at promotion, every earlier stage of the route
                          included (S1 counts Stage 0; S1d starts from random initialisation); "$\\geq$" when a seed never met the
                          threshold (it is counted at its last step); "--" where the rule does not apply.
  Cost (h)                IQM over seeds of the wall-clock hours of the route to the arm's last checkpoint (the policy
                          scored), cost model of cur5_results_schema; "--" for the patterns (no training).
  Deep / Shelf / Shallow / All (%)   benchmark success with the forecast-error estimate observed: IQM over seeds of
                          each seed's site-mean success (cur5_common); one run for a pattern; "--" for S1 and S1d,
                          which are not scored on the benchmark.
  Median time (steps)     IQM over seeds of the median time to capture over the nine sites' 900 episodes, a failure
                          counted at the 865-step limit; one run for a pattern.
With --mock every number is wrapped in \\mockval{...} (main.tex prints it in red; the file also defines a red
fallback if \\mockval is undefined) and the file says MOCK at the top. The same statistics with their intervals go to
figures/generated/table_cur5_results_numbers.json (for mock data output/table_cur5_results_numbers_MOCK.json).
Run from the repository root: python experiments/paper_c/figures/make_cur5_table.py [--mock]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the script also runs under python -I

import numpy as np  # noqa: E402

import cur5_common as C  # noqa: E402
import cur5_results_schema as S  # noqa: E402
import style  # noqa: E402

NAME = "table_cur5_results"
GROUPS = [["S1", "S1d"], ["S2", "S2d"], ["S3", "S3f2d", "S3d"], ["S4a", "S4b"]]
#: arm -> the row label a reader sees (CLAUDE.md, Section 2: no run codes in the paper)
ROW_NAME = {"S3f2d": "S3 (from S2d)"}
DASH = "--"

HEADER = r"""%   \begin{tabular}{lrrrrrrr}
%   \toprule
%    & \multicolumn{2}{c}{Training} & \multicolumn{4}{c}{Benchmark success (\%)} & Median time \\
%   \cmidrule(lr){2-3}\cmidrule(lr){4-7}
%   Policy & Steps to promotion (M) & Cost (h) & Deep & Shelf & Shallow & All & to capture (steps) \\
%   \midrule
%   \input table_cur5_results.tex
%   \bottomrule
%   \end{tabular}"""


def fmt_cost(h: float) -> str:
    return f"{h:.1f}" if h < 10 else f"{h:.0f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_args(ap)
    args = ap.parse_args()
    paper_dir = Path(args.out) if args.out else style.OUT.parents[1]   # .../PaperC_CurriculumSimToReal
    R = C.prepare(args, "make_cur5_table.py")
    mock = S.is_mock(R)

    def num(s: str) -> str:
        return rf"\mockval{{{s}}}" if mock else s

    rows, nums = [], {"table": NAME, "script": "experiments/paper_c/figures/make_cur5_table.py", "mock": mock,
                      "source": R.get("source"), "rows": {}}
    for gi, group in enumerate(GROUPS):
        for arm in group:
            rec = {}
            cells = [ROW_NAME.get(arm, arm)]
            recs = C.arm_seed_records(R, arm)
            if S.ARMS[arm]["promotion"] and recs:
                p = C.promotion_summary(R, arm)
                rec["steps_to_promotion"] = {"iqm_M": p["iqm"] / 1e6, "promoted": f"{p['n_promoted']}/{p['n_seeds']}",
                                             "per_seed_M": {s: None if v is None else v / 1e6 for s, v in p["per_seed"].items()}}
                if p["n_promoted"] == 0:
                    cells.append(num(r"$>$" + f"{p['iqm'] / 1e6:.1f}"))   # never promoted: all censored at the end
                else:
                    cells.append(num((r"$\geq$" if p["censored"] else "") + f"{p['iqm'] / 1e6:.1f}"))
            else:
                cells.append(DASH)
            if recs:
                cc, clo, chi = C.cost_iqm(R, arm)
                cells.append(num(fmt_cost(cc)))
                rec["cost_h"] = {"iqm": cc, "ci95": [clo, chi],
                                 "per_seed": {s: C.route_cost_hours(R, arm, s) for s in recs}}
            else:
                cells.append(DASH)
            if S.ARMS[arm]["final"] and arm in R["benchmark"]["policies"]:
                rec["success_pct"] = {}
                for regime in (*S.REGIMES, None):
                    v, lo, hi = C.success_iqm(R, arm, "estimate", regime)
                    cells.append(num(f"{100 * v:.0f}"))
                    rec["success_pct"][regime or "all"] = {"iqm": 100 * v, "ci95": [100 * lo, 100 * hi]}
                med = C.median_time_per_seed(R, arm, "estimate", None)
                v, lo, hi = C.strat_boot_iqm(med, f"median_time/{arm}")
                cells.append(num(f"{v:.0f}"))
                rec["median_time_steps"] = {"iqm": v, "ci95": [lo, hi], "per_seed": med}
            else:
                cells += [DASH] * 5
            rows.append(" & ".join(cells) + r" \\")
            nums["rows"][arm] = rec
        if gi < len(GROUPS) - 1:
            rows.append(r"\addlinespace")
    rows.append(r"\midrule")
    for pid, name in S.PATTERNS.items():
        if pid not in R["benchmark"]["patterns"]:
            rows.append(" & ".join([name] + [DASH] * 7) + r" \\")
            continue
        cells = [name, DASH, DASH]
        rec = {"success_pct": {}}
        for regime in (*S.REGIMES, None):
            v = C.pattern_success(R, pid, regime)
            cells.append(num(f"{100 * v:.0f}"))
            rec["success_pct"][regime or "all"] = 100 * v
        med = C.pattern_median_time(R, pid, None)
        cells.append(num(f"{med:.0f}"))
        rec["median_time_steps"] = med
        rows.append(" & ".join(cells) + r" \\")
        nums["rows"][pid] = rec

    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    head = [f"% {NAME}.tex: written by experiments/paper_c/figures/make_cur5_table.py on {stamp}",
            f"% from {R.get('source')}"]
    if mock:
        head += ["% " + "!" * 96,
                 f"% MOCK: {S.MOCK_WARNING}. Every number is invented (cur5_results_schema.mock_results) and wrapped in",
                 "% \\mockval{...}; rerun without --mock on the real cur5_results.json before submission.",
                 "% " + "!" * 96]
    head += ["% Tabular BODY only, for the table environment in main.tex that holds the header. Input it WITHOUT braces,",
             "% \\input table_cur5_results.tex (the TeX primitive): LaTeX's \\input{...} runs file hooks after the file that",
             "% open a new table row, so the \\bottomrule after it stops with 'Misplaced \\noalign' (TeX Live 2024). Header assumed:",
             HEADER,
             "% Steps to promotion: IQM over seeds of the cumulative steps at promotion (earlier stages included);",
             "%   $\\geq$: a seed did not meet the threshold and is counted at its last step; $>$: no seed met it",
             "%   (the value is the IQM of the last steps); --: not applicable.",
             "% Cost: IQM over seeds of the route's wall-clock hours to the scored checkpoint (cost model, Section IV-G).",
             "% Success: benchmark, forecast-error estimate observed; IQM over seeds of the site-mean success.",
             "% Median time: IQM over seeds of the median time to capture over 900 episodes, failures at 865 steps.",
             "% Patterns: one run on the same episodes; no training."]
    body = []
    if mock:   # a red fallback, so the mock table also compiles where \mockval is not defined
        body.append(r"\ifdefined\mockval\else\gdef\mockval#1{{\color{red}#1}}\fi%")
    body += rows
    text = "\n".join(head + body) + "\n"
    out = paper_dir / f"{NAME}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print("wrote", out)
    C.write_numbers(nums, NAME, mock)
    width = max(len(r) for r in rows)
    print("\n".join("  " + r for r in rows) if width < 200 else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
