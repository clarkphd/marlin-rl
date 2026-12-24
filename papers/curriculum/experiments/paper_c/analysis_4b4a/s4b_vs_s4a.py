#!/usr/bin/env python3
"""Why does Stage 4B beat Stage 4A at some sites? (analysis of 1 Dec 2026; read-only on every record)

Reads the 900-episode benchmark records (output/benchmark_cur5_mismatch/*__nominal.json; all share the same episodes,
keyed by (site, episode)), the direct-transit record (benchmark_cur5/oracle__ch6.json, via paper_records), the
training record summary output/paper_budget.json and output/site_acoustics.json.
Writes analysis_4b4a/s4b_vs_s4a.json. Prints the tables used in the report.

Statistics
  per seed      capture rate (%) and median oracle time percentage P_o = 100 x median(T / T_direct), failed episodes at
                the 865-step limit (as paper_bench.py).
  over seeds    mean with a 95 % t interval (4 d.o.f.).
  seed pairing  4A seed s and 4B seed s share Stages 0 to 2 up to the Stage 2 hand-over, so pairing by seed number is
                the natural pairing. Paired t test over the five per-seed differences; Welch t test over the five seed
                means of each arm (unpaired); per seed pair, exact McNemar on the same episodes; stacked exact McNemar
                over all five seed pairs (episode x seed pairs; ignores between-seed variance, reported for completeness).
                Holm over the nine sites (or four groups) for the paired t tests.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
PC = HERE.parent
sys.path.insert(0, str(PC))
import paper_records as R  # noqa: E402

MM = PC / "output" / "benchmark_cur5_mismatch"
SEEDS = [42, 43, 44, 45, 46]
LIMIT = R.LIMIT
SQUARE_M, N_SQ = 3000.0, 15
SCOPES = {"all": list(R.SITES), **{g: list(v) for g, v in R.GROUPS.items()}, **{s: [s] for s in R.SITES}}
KEYS = [(s, i) for s in R.SITES for i in range(100)]
SITE_ARR = np.array([k[0] for k in KEYS])
ACOU = json.loads((PC / "output" / "site_acoustics.json").read_text())

RECORDS = {
    "s4a": "cur5_s4a_seed{s}_final", "s4b": "cur5_s4b_seed{s}_cap200", "s2": "cur5_s2_seed{s}_final",
    "s3": "cur5_s3_seed{s}_final", "s4b100": "cur5_s4b_seed{s}_at100M", "s4a20": "cur5_s4a_seed{s}_at20M",
    "s2_125": "cur5_s2_seed{s}_at125M", "s3_15": "cur5_s3_seed{s}_at15M",
}


def tci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return {"n": len(v), "mean": float(v.mean()) if len(v) else None, "lo": None, "hi": None}
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return {"n": len(v), "mean": float(v.mean()), "lo": float(v.mean() - h), "hi": float(v.mean() + h), "sd": float(v.std(ddof=1))}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def mcnemar(a_only, b_only):
    n = a_only + b_only
    return 1.0 if n == 0 else float(stats.binomtest(min(a_only, b_only), n, 0.5).pvalue)


class Rec:
    def __init__(self, path: Path, direct: np.ndarray):
        ep = R.load(path)
        self.succ = np.array([bool(ep[k]["success"]) for k in KEYS])
        self.steps = np.array([int(ep[k]["steps"]) for k in KEYS])
        self.T = np.where(self.succ, self.steps, LIMIT).astype(float)
        self.mult = self.T / direct
        self.fd = np.array([np.nan if ep[k].get("first_detection_step") is None else float(ep[k]["first_detection_step"]) for k in KEYS])
        self.ndet = np.array([int(ep[k].get("n_detected") or 0) for k in KEYS])
        depth_mean, depth_frac, squares, sq_rate = [], [], [], []
        for k in KEYS:
            e = ep[k]
            p = e.get("pos4") or e["pos"][::4]
            p = np.asarray(p, float)
            z = p[:, 2]
            depth_mean.append(z.mean())
            depth_frac.append((z / ACOU[k[0]]["depth_m"]["median"]).mean())
            code = (np.clip(p[:, 0] // SQUARE_M, 0, N_SQ - 1) * N_SQ + np.clip(p[:, 1] // SQUARE_M, 0, N_SQ - 1)).astype(int)
            squares.append(len(set(code.tolist())))
            sq_rate.append(len(set(code.tolist())) / max(1, len(code)) * 100)  # squares per 100 recorded positions
        self.depth = np.array(depth_mean)
        self.depth_frac = np.array(depth_frac)
        self.squares = np.array(squares, float)
        self.sq_rate = np.array(sq_rate)

    def stat(self, sites):
        m = np.isin(SITE_ARR, sites)
        det = m & (self.ndet > 0)
        cap = m & self.succ
        capdet = det & self.succ
        fail = m & ~self.succ
        homing = (self.steps - self.fd)[capdet]
        return {
            "capture": 100 * self.succ[m].mean(),
            "Po_median": 100 * float(np.median(self.mult[m])),
            "Po_mean": 100 * float(self.mult[m].mean()),
            "detected_pct": 100 * det.sum() / m.sum(),
            "capture_given_detected": 100 * capdet.sum() / det.sum() if det.sum() else np.nan,
            "first_det_median": float(np.median(self.fd[det])) if det.sum() else np.nan,
            "homing_median": float(np.median(homing)) if len(homing) else np.nan,
            "steps_with_det_pct": 100 * self.ndet[m].sum() / self.steps[m].sum(),
            "depth_mean_m": float(self.depth[m].mean()),
            "depth_frac_median_depth": float(self.depth_frac[m].mean()),
            "squares_failed": float(self.squares[fail].mean()) if fail.sum() else np.nan,
            "squares_per100pos_all": float(self.sq_rate[m].mean()),
            "captured_steps_median": float(np.median(self.steps[cap])) if cap.sum() else np.nan,
        }


def main():
    direct_map = R.direct_transit()
    direct = np.array([direct_map[k] for k in KEYS], float)
    recs = {}
    for arm, pat in RECORDS.items():
        for s in SEEDS:
            p = MM / f"{pat.format(s=s)}__nominal.json"
            if p.exists():
                recs[(arm, s)] = Rec(p, direct)
    out = {"available": sorted(f"{a}_{s}" for a, s in recs)}

    # ---------- 1. capture and P_o, 4B against 4A
    comp = {}
    for sc, sites in SCOPES.items():
        m = np.isin(SITE_ARR, sites)
        row = {}
        for metric in ("capture", "Po_median"):
            a = [recs[("s4a", s)].stat(sites)[metric] for s in SEEDS]
            b = [recs[("s4b", s)].stat(sites)[metric] for s in SEEDS]
            d = [y - x for x, y in zip(a, b)]
            pt = stats.ttest_rel(b, a)
            wt = stats.ttest_ind(b, a, equal_var=False)
            row[metric] = {"a": a, "b": b, "A": tci(a), "B": tci(b), "diff": tci(d), "diff_per_seed": d,
                           "p_paired_t": float(pt.pvalue), "p_welch": float(wt.pvalue),
                           "pairs_b_better": int(sum((x > 0) if metric == "capture" else (x < 0) for x in d))}
        # McNemar per seed pair and stacked
        per, ao, bo = [], 0, 0
        for s in SEEDS:
            A, B = recs[("s4a", s)].succ, recs[("s4b", s)].succ
            a_only, b_only = int((A & ~B & m).sum()), int((B & ~A & m).sum())
            ao += a_only
            bo += b_only
            per.append({"seed": s, "a_only": a_only, "b_only": b_only, "p": mcnemar(a_only, b_only)})
        row["mcnemar_per_seed"] = per
        row["mcnemar_stacked"] = {"a_only": ao, "b_only": bo, "p": mcnemar(ao, bo)}
        # time: per seed pair Wilcoxon on the paired time multiple; stacked
        pw = []
        da = np.concatenate([recs[("s4b", s)].mult[m] - recs[("s4a", s)].mult[m] for s in SEEDS])
        for s in SEEDS:
            dd = recs[("s4b", s)].mult[m] - recs[("s4a", s)].mult[m]
            pw.append(float(stats.wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0)
        row["wilcoxon_time_per_seed_p"] = pw
        row["wilcoxon_time_stacked_p"] = float(stats.wilcoxon(da).pvalue) if np.any(da != 0) else 1.0
        row["time_mult_diff_mean_stacked_pct"] = float(100 * da.mean())
        comp[sc] = row
    for fam in (list(R.SITES), ["deep", "grand_banks", "gravel", "shallow"]):
        for metric in ("capture", "Po_median"):
            adj = holm([comp[sc][metric]["p_paired_t"] for sc in fam])
            for sc, p in zip(fam, adj):
                comp[sc][metric]["p_paired_t_holm"] = p
            adjw = holm([comp[sc][metric]["p_welch"] for sc in fam])
            for sc, p in zip(fam, adjw):
                comp[sc][metric]["p_welch_holm"] = p
        adj = holm([comp[sc]["mcnemar_stacked"]["p"] for sc in fam])
        for sc, p in zip(fam, adj):
            comp[sc]["mcnemar_stacked"]["p_holm"] = p
    out["compare"] = comp

    # ---------- 2b. starting point: S2 against S3, and the gain within each final stage
    start = {}
    for sc, sites in SCOPES.items():
        r = {}
        for metric in ("capture", "Po_median"):
            v = {arm: [recs[(arm, s)].stat(sites)[metric] for s in SEEDS] for arm in ("s2", "s3", "s4a", "s4b")}
            r[metric] = {arm: tci(v[arm]) for arm in v}
            r[metric]["per_seed"] = v
            r[metric]["s2_minus_s3"] = tci([x - y for x, y in zip(v["s2"], v["s3"])])
            r[metric]["s4b_minus_s2"] = tci([x - y for x, y in zip(v["s4b"], v["s2"])])
            r[metric]["s4a_minus_s3"] = tci([x - y for x, y in zip(v["s4a"], v["s3"])])
            i4 = [SEEDS.index(s) for s in (42, 43, 44, 46)]   # seeds whose final Stage 2 / Stage 3 policy is the hand-over
            r[metric]["s2_minus_s3_4seeds"] = tci([v["s2"][i] - v["s3"][i] for i in i4])
            r[metric]["s4b_minus_s4a_4seeds"] = tci([v["s4b"][i] - v["s4a"][i] for i in i4])
        start[sc] = r
    out["start"] = start

    # ---------- 2a. training amount: checkpoints
    amt = {}
    for sc, sites in SCOPES.items():
        r = {}
        for arm in ("s4b100", "s4b", "s4a20", "s4a", "s2_125", "s2", "s3_15", "s3"):
            seeds = [s for s in SEEDS if (arm, s) in recs]
            r[arm] = {"seeds": seeds, "capture": tci([recs[(arm, s)].stat(sites)["capture"] for s in seeds]),
                      "Po_median": tci([recs[(arm, s)].stat(sites)["Po_median"] for s in seeds])}
        # paired 4B at 100M vs 200M, and 4A at 20M vs 30M (seeds with both)
        r["s4b_200_minus_100"] = tci([recs[("s4b", s)].stat(sites)["capture"] - recs[("s4b100", s)].stat(sites)["capture"] for s in SEEDS])
        s20 = [s for s in SEEDS if ("s4a20", s) in recs]
        r["s4a_30_minus_20"] = tci([recs[("s4a", s)].stat(sites)["capture"] - recs[("s4a20", s)].stat(sites)["capture"] for s in s20])
        r["s4b100_minus_s4a"] = tci([recs[("s4b100", s)].stat(sites)["capture"] - recs[("s4a", s)].stat(sites)["capture"] for s in SEEDS])
        amt[sc] = r
    out["amount"] = amt
    bud = json.loads((PC / "output" / "paper_budget.json").read_text())
    tr = {}
    for arm in ("S2", "S3", "S4a", "S4b"):
        a = bud["arms"][arm]
        tr[arm] = {"budget": a["budget"], "hours": {s: r["hours"] for s, r in a["seeds"].items()},
                   "episodes": {s: (r["rollout"] or {}).get("episodes") for s, r in a["seeds"].items()},
                   "rate": {s: r["rate_elapsed"] for s, r in a["seeds"].items()},
                   "threshold_step": {s: r["threshold_step"] for s, r in a["seeds"].items()},
                   "level_full": {s: r["levels"].get("Full") for s, r in a["seeds"].items()},
                   "hyper": {k: a["config"].get(k) for k in ("learning_rate", "n_epochs", "clip_range", "ent_coef", "eval_freq")}}
    tr["chain_hours_before_stage3"] = {s: v["hours_before_stage3"] for s, v in bud["compute"]["chain_hours"].items()}
    tr["s4b_extension"] = bud["stage4b_extension"]["by_seed"]
    out["training"] = tr

    # ---------- 2c. site character and per-site difference
    rows = []
    for s in R.SITES:
        d = ACOU[s]["depth_m"]
        rows.append({"site": s, "depth_median": d["median"], "depth_min": d["min"], "depth_max": d["max"],
                     "rel_range": (d["max"] - d["min"]) / d["median"],
                     "diff_capture": comp[s]["capture"]["diff"]["mean"], "diff_Po": comp[s]["Po_median"]["diff"]["mean"],
                     "s2_minus_s3": start[s]["capture"]["s2_minus_s3"]["mean"]})
    out["sites"] = rows
    dc = [r["diff_capture"] for r in rows]
    out["spearman"] = {
        "diff_vs_rel_range": [float(x) for x in stats.spearmanr(dc, [r["rel_range"] for r in rows])],
        "diff_vs_depth": [float(x) for x in stats.spearmanr(dc, [r["depth_median"] for r in rows])],
        "diff_vs_s2_minus_s3": [float(x) for x in stats.spearmanr(dc, [r["s2_minus_s3"] for r in rows])],
    }

    # ---------- 2d. behaviour
    beh = {}
    keys = ["capture", "detected_pct", "capture_given_detected", "first_det_median", "homing_median", "steps_with_det_pct",
            "depth_mean_m", "depth_frac_median_depth", "squares_failed", "squares_per100pos_all", "captured_steps_median"]
    for sc, sites in SCOPES.items():
        r = {}
        for k in keys:
            a = [recs[("s4a", s)].stat(sites)[k] for s in SEEDS]
            b = [recs[("s4b", s)].stat(sites)[k] for s in SEEDS]
            d = [y - x for x, y in zip(a, b)]
            r[k] = {"A": tci(a), "B": tci(b), "diff": tci(d), "p_paired_t": float(stats.ttest_rel(b, a).pvalue) if np.nanstd(d) > 0 else 1.0}
        beh[sc] = r
    out["behaviour"] = beh

    # ---------- 2e. seed variance: leave one seed pair out; is one 4A seed an outlier?
    sv = {}
    for sc in SCOPES:
        a = np.array(comp[sc]["capture"]["a"])
        b = np.array(comp[sc]["capture"]["b"])
        d = b - a
        loo = [float(np.delete(d, i).mean()) for i in range(5)]
        loo_p = [float(stats.ttest_rel(np.delete(b, i), np.delete(a, i)).pvalue) for i in range(5)]
        za = (a - a.mean()) / a.std(ddof=1) if a.std(ddof=1) > 0 else np.zeros(5)
        sv[sc] = {"diff": d.tolist(), "loo_mean": loo, "loo_p": loo_p, "min_b_minus_max_a": float(b.min() - a.max()),
                  "worst_a_seed": SEEDS[int(a.argmin())], "worst_a_z": float(za.min()),
                  "b_sd": float(b.std(ddof=1)), "a_sd": float(a.std(ddof=1)),
                  "a_minus_worst_dropped_mean_diff": float(np.delete(d, int(a.argmin())).mean())}
    out["seed_variance"] = sv

    def fix(o):
        if isinstance(o, dict):
            return {str(k): fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    (HERE / "s4b_vs_s4a.json").write_text(json.dumps(fix(out), indent=1))

    # ---------- print
    f = lambda x, n=1: "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{n}f}"
    print("\n== 1. capture (%) and P_o (%), 4A vs 4B, mean [95% t]; diff = 4B-4A paired by seed")
    for sc in SCOPES:
        c, t = comp[sc]["capture"], comp[sc]["Po_median"]
        print(f"{sc:13s} cap A {f(c['A']['mean'])} [{f(c['A']['lo'])},{f(c['A']['hi'])}] B {f(c['B']['mean'])} [{f(c['B']['lo'])},{f(c['B']['hi'])}] "
              f"d {f(c['diff']['mean'])} [{f(c['diff']['lo'])},{f(c['diff']['hi'])}] pt {c['p_paired_t']:.3f} holm {c.get('p_paired_t_holm',c['p_paired_t']):.3f} pw {c['p_welch']:.3f} "
              f"B>A {c['pairs_b_better']}/5 McN-stack {comp[sc]['mcnemar_stacked']['b_only']}:{comp[sc]['mcnemar_stacked']['a_only']} p {comp[sc]['mcnemar_stacked']['p']:.2g} "
              f"perseed p<.05 {[ (x['seed'], '+' if x['b_only']>x['a_only'] else '-') for x in comp[sc]['mcnemar_per_seed'] if x['p']<0.05]}")
        print(f"{'':13s} Po  A {f(t['A']['mean'],0)} [{f(t['A']['lo'],0)},{f(t['A']['hi'],0)}] B {f(t['B']['mean'],0)} [{f(t['B']['lo'],0)},{f(t['B']['hi'],0)}] "
              f"d {f(t['diff']['mean'],0)} [{f(t['diff']['lo'],0)},{f(t['diff']['hi'],0)}] pt {t['p_paired_t']:.3f} holm {t.get('p_paired_t_holm',t['p_paired_t']):.3f} pw {t['p_welch']:.3f} "
              f"B faster {t['pairs_b_better']}/5 wilcox-stack p {comp[sc]['wilcoxon_time_stacked_p']:.2g} perseed {[round(p,3) for p in comp[sc]['wilcoxon_time_per_seed_p']]}")
    print("\n== 2b. starting point (capture)")
    for sc in SCOPES:
        r = start[sc]["capture"]
        print(f"{sc:13s} S2 {f(r['s2']['mean'])} S3 {f(r['s3']['mean'])} 4A {f(r['s4a']['mean'])} 4B {f(r['s4b']['mean'])} | S2-S3 {f(r['s2_minus_s3']['mean'])} [{f(r['s2_minus_s3']['lo'])},{f(r['s2_minus_s3']['hi'])}] "
              f"4B-S2 {f(r['s4b_minus_s2']['mean'])} [{f(r['s4b_minus_s2']['lo'])},{f(r['s4b_minus_s2']['hi'])}] 4A-S3 {f(r['s4a_minus_s3']['mean'])} [{f(r['s4a_minus_s3']['lo'])},{f(r['s4a_minus_s3']['hi'])}] "
              f"| 4 seeds: S2-S3 {f(r['s2_minus_s3_4seeds']['mean'])} 4B-4A {f(r['s4b_minus_s4a_4seeds']['mean'])}")
    print("\n== 2a. checkpoints (capture)")
    for sc in SCOPES:
        r = amt[sc]
        print(f"{sc:13s} 4B@100 {f(r['s4b100']['capture']['mean'])} 4B@200 {f(r['s4b']['capture']['mean'])} (200-100 {f(r['s4b_200_minus_100']['mean'])} [{f(r['s4b_200_minus_100']['lo'])},{f(r['s4b_200_minus_100']['hi'])}]) "
              f"4A@20 {f(r['s4a20']['capture']['mean'])} n{len(r['s4a20']['seeds'])} 4A@30 {f(r['s4a']['capture']['mean'])} (30-20 {f(r['s4a_30_minus_20']['mean'])}) "
              f"4B@100-4A {f(r['s4b100_minus_s4a']['mean'])} [{f(r['s4b100_minus_s4a']['lo'])},{f(r['s4b100_minus_s4a']['hi'])}] S2@125 {f(r['s2_125']['capture']['mean'])} S3@15 {f(r['s3_15']['capture']['mean'])}")
    print("\n== 2c. sites")
    for r in rows:
        print(f"{r['site']:13s} depth {r['depth_min']:.0f}-{r['depth_median']:.0f}-{r['depth_max']:.0f} rel {r['rel_range']:.2f} dcap {f(r['diff_capture'])} dPo {f(r['diff_Po'],0)} S2-S3 {f(r['s2_minus_s3'])}")
    print(out["spearman"])
    print("\n== 2d. behaviour, A -> B (diff, paired p)")
    for sc in SCOPES:
        print(sc, "  ".join(f"{k}: {f(beh[sc][k]['A']['mean'])}->{f(beh[sc][k]['B']['mean'])} (p {beh[sc][k]['p_paired_t']:.3f})" for k in keys))
    print("\n== 2e. seed variance (capture)")
    for sc in SCOPES:
        v = sv[sc]
        print(f"{sc:13s} d {[round(x,1) for x in v['diff']]} loo {[round(x,1) for x in v['loo_mean']]} loo_p {[round(x,3) for x in v['loo_p']]} minB-maxA {f(v['min_b_minus_max_a'])} worstA {v['worst_a_seed']} z {f(v['worst_a_z'],2)} sdA {f(v['a_sd'])} sdB {f(v['b_sd'])}")
    print("\n== training")
    for arm in ("S2", "S3", "S4a", "S4b"):
        t = tr[arm]
        print(arm, t["budget"], {s: round(h, 1) for s, h in t["hours"].items()}, {s: round(e or 0) for s, e in t["episodes"].items()},
              {s: round(r or 0) for s, r in t["rate"].items()}, t["threshold_step"], t["level_full"], t["hyper"])
    print("chain hours before S3", {s: round(h, 1) for s, h in tr["chain_hours_before_stage3"].items()})


if __name__ == "__main__":
    main()
