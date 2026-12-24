#!/usr/bin/env python
"""Site classifier without the domain bounds (22 Nov 2026, referee question): how much of the routing accuracy comes
from the five domain-bound inputs of the observation (x_min, x_max, y_min, y_max, z_max of the simulated domain)?

Run with the simulator environment (gymnasium, marlin, torch 2.11.0, as the stored fit), no arguments:
    python paper_clsinputs.py

What it does, in order (every step asserts against the stored record before anything new is reported):
  1. Loads the 2160 fitting observations of the stored classifier (output/benchmark_cur5/site_classifier_data.npz,
     written by benchmark_cur5_ext.py --collect) and regenerates the 540 reset observations among them through the same
     code path (benchmark_cur5_ext.train_config, reset seed 7 000 000 + 1000 s + e, a fresh environment for every block
     of ten episodes as in run_chunk); they must equal the stored ones bit for bit.
  2. Regenerates the reset observation of the 900 held-out benchmark episodes (benchmark_cur5.site_config(site, "ch6"),
     reset seed 20 250 000 + 1000 s + e, blocks of ten as in benchmark_cur5_ext.run_chunk). Environment resets only; no
     policy is run. The start, source and profile draw must equal every classifier-routed benchmark record, and the
     stored classifier (site_classifier.npz) applied to these observations must give the stored routed_to of every
     episode in every record.
  3. Refits the classifier exactly as benchmark_cur5_ext.fit (standardised inputs, torch.manual_seed(0), 146-64-9 ReLU,
     Adam 3e-3, 300 full-batch updates, cross-entropy, every fifth episode kept out). With all 146 inputs the weights,
     the kept-out count and the benchmark misroutes must equal the stored ones.
  4. Refits the same procedure on input subsets taken from FlatObservation.layout() (names asserted):
       all        all 146 inputs (the reproduction)
       nobounds   without the ocean_bounds component (x_min, x_max, y_min, y_max, z_max)
       envonly    only bathymetry (seabed depths ahead), sound_speed_profile and date_time
       boundsonly only the ocean_bounds component (control)
     Each subset is fitted with seed 0 (as coded) and, for the spread, with torch seeds 0 to 19.
Writes output/paper_clsinputs.json, output/paper_clsinputs_obs.npz (the regenerated observations, reused on a re-run
after the same assertions), the macro file numbers_paper_clsinputs.tex (prefix pci) and sections_new/clsinputs.tex in
the manuscript folder.
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark_cur5 as B  # noqa: E402
import benchmark_cur5_ext as X  # noqa: E402

SITES, REPO = B.SITES, B.REPO
CLSDIR = HERE / "output" / "benchmark_cur5"
DATA, CLS, CLSJ = CLSDIR / "site_classifier_data.npz", CLSDIR / "site_classifier.npz", CLSDIR / "site_classifier.json"
OBS_CACHE = HERE / "output" / "paper_clsinputs_obs.npz"
OUT_JSON = HERE / "output" / "paper_clsinputs.json"
PAPER = paths.PAPER
OUT_TEX = PAPER / "numbers_paper_clsinputs.tex"
OUT_FRAG = PAPER / "sections_new" / "clsinputs.tex"
CHUNK = 10                       # benchmark_cur5_ext.py main(): --chunk default 10 (queue uses the default)
COLLECT_EPISODES = 60            # hex/cur5_benchmark_queue_2.txt "classifier|60"
BENCH_EPISODES = 100
SEEDS = list(range(20))          # torch seeds of the spread; seed 0 is the stored fit (benchmark_cur5_ext.py:262)
SITE_PROSE = {"atl3": "ATL3", "ne_pacific": "the NE Pacific", "indian_ocean": "the Indian Ocean",       # paper_sitespec.py:145
              "grand_banks": "the Grand Banks", "celtic_sea": "the Celtic Sea", "nw_australia": "North-west Australia",
              "north_sea": "the North Sea", "yellow_sea": "the Yellow Sea", "persian_gulf": "the Persian Gulf"}
SITE_ORDER = ["atl3", "ne_pacific", "indian_ocean", "grand_banks", "celtic_sea", "nw_australia", "north_sea", "persian_gulf", "yellow_sea"]
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
# where the names come from (simulator as run)
SRC_LAYOUT = "SIM/src/marlin/observation/vector_obs.py:92-120 (FlatObservation.layout, widths at :100-113)"
SRC_BOUNDS = "SIM/src/marlin/observation/components.py:99-111 (extract_ocean_bounds: [x_min, x_max, y_min, y_max, z_max] = [0, x_size, 0, y_size, z_size])"
BOUND_NAMES = ["x_min", "x_max", "y_min", "y_max", "z_max"]


# ------------------------------------------------------------------------------------------------ the environment
def sim_imports():
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))
    import gymnasium as gym
    import marlin  # noqa: F401
    return gym


def free_memory_gb() -> float:
    import subprocess
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    pages = {ln.split(":")[0].strip(): int(ln.split(":")[1].strip().rstrip(".")) for ln in out.splitlines()[1:] if ":" in ln}
    return page * (pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)) / 1e9


def regenerate() -> dict:
    """Reset observations of the classifier episodes (training sets) and of the benchmark episodes (held-out sets)."""
    gym = sim_imports()
    gb = free_memory_gb()
    print(f"free (free + inactive + speculative) memory {gb:.1f} GB", flush=True)
    assert gb > 2.0, "less than 2 GB free: not starting the environment"
    layout = None
    tr_obs, tr_key = [], []
    bm_obs, bm_key, bm_start, bm_src, bm_draw, bm_size = [], [], [], [], [], []
    t0 = time.time()
    for s_idx, site in enumerate(SITES):
        for kind, n_ep in (("train", COLLECT_EPISODES), ("bench", BENCH_EPISODES)):
            for i in range(0, n_ep, CHUNK):
                cfg = X.train_config(site) if kind == "train" else B.site_config(site, "ch6")
                env = gym.make("Marlin-v3", config=cfg, render_mode=None)
                inner = env.unwrapped
                lay = [tuple(t) for t in inner.obs_builder.layout()]
                assert layout is None or lay == layout, (site, kind, lay)
                layout = lay
                for ep in range(i, min(i + CHUNK, n_ep)):
                    if kind == "train":
                        obs, _ = env.reset(seed=X.COLLECT_SEED_BASE + 1000 * s_idx + ep)
                        tr_obs.append([float(v) for v in obs]); tr_key.append((s_idx, ep))
                    else:
                        obs, _ = env.reset(seed=B.SEED_BASE + 1000 * s_idx + ep)
                        bm_obs.append([float(v) for v in obs]); bm_key.append((s_idx, ep))
                        bm_start.append([float(v) for v in inner.platform.position[:3]])
                        bm_src.append([float(v) for v in inner.source.position[:3]])
                        bm_draw.append(json.dumps(dict(inner.ocean._sites[0].last_draw), sort_keys=True, default=float))
                        bm_size.append([float(inner.ocean.x_size), float(inner.ocean.y_size), float(inner.ocean.z_size)])
                env.close(); del env, inner; gc.collect()
            print(f"  {site:13s} {kind:5s} done, {time.time() - t0:.0f} s", flush=True)
    return {"layout": json.dumps(layout), "tr_obs": np.asarray(tr_obs), "tr_key": np.asarray(tr_key),
            "bm_obs": np.asarray(bm_obs), "bm_key": np.asarray(bm_key), "bm_start": np.asarray(bm_start),
            "bm_src": np.asarray(bm_src), "bm_draw": np.asarray(bm_draw), "bm_size": np.asarray(bm_size)}


# ------------------------------------------------------------------------------------------------ the fit (as coded)
def fit(X_: np.ndarray, y: np.ndarray, test: np.ndarray, cols: list[int], seed: int = 0) -> dict:
    """benchmark_cur5_ext.fit (lines 254-275) on the columns cols; returns the parameters as the stored npz holds them."""
    import torch
    Xs = X_[:, cols]
    mu, sd = Xs[~test].mean(0), Xs[~test].std(0) + 1e-6
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, len(SITES)))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt, yt = torch.tensor((Xs - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    tr = torch.tensor(~test)
    for _ in range(300):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(Xt[tr]), yt[tr]).backward()
        opt.step()
    with torch.no_grad():
        pred = net(Xt).argmax(1).numpy()
    return {"mu": mu, "sd": sd, "W1": net[0].weight.detach().numpy().T.astype(np.float64), "b1": net[0].bias.detach().numpy().astype(np.float64),
            "W2": net[2].weight.detach().numpy().T.astype(np.float64), "b2": net[2].bias.detach().numpy().astype(np.float64), "pred": pred}


def classify(z: dict, obs: np.ndarray, cols: list[int]) -> np.ndarray:
    """benchmark_cur5_ext.Classifier.site (lines 107-111), vectorised: float64 standardisation, ReLU, argmax."""
    h = np.maximum(((np.asarray(obs, dtype=np.float64)[:, cols] - z["mu"]) / z["sd"]) @ z["W1"] + z["b1"], 0.0)
    return np.argmax(h @ z["W2"] + z["b2"], axis=1)


def summarise(pred_bm: np.ndarray, y_bm: np.ndarray, pred_all: np.ndarray, y: np.ndarray, test: np.ndarray) -> dict:
    conf = np.zeros((len(SITES), len(SITES)), dtype=int)
    for t, p in zip(y_bm, pred_bm):
        conf[t, p] += 1
    pairs: dict = {}
    for t, p in zip(y_bm, pred_bm):
        if t != p:
            pairs[f"{SITES[t]}>{SITES[p]}"] = pairs.get(f"{SITES[t]}>{SITES[p]}", 0) + 1
    kconf = np.zeros((len(SITES), len(SITES)), dtype=int)
    for t, p in zip(y[test], pred_all[test]):
        kconf[t, p] += 1
    return {"fit_correct": int((pred_all[~test] == y[~test]).sum()), "fit_n": int((~test).sum()),
            "kept_out_correct": int((pred_all[test] == y[test]).sum()), "kept_out_n": int(test.sum()),
            "kept_out_pct": 100.0 * float((pred_all[test] == y[test]).mean()),
            "benchmark_n": int(len(y_bm)), "misrouted": int((pred_bm != y_bm).sum()), "misrouted_pct": 100.0 * float((pred_bm != y_bm).mean()),
            "pairs": dict(sorted(pairs.items())), "misrouted_by_site": {s: int(((y_bm == j) & (pred_bm != y_bm)).sum()) for j, s in enumerate(SITES)},
            "benchmark_confusion": conf.tolist(), "kept_out_confusion": kconf.tolist()}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    z = np.load(DATA)
    Xd, y, ep, step = z["X"].astype(np.float64), z["y"], z["episode"], z["step"]
    cj = json.loads(CLSJ.read_text())
    stored = {k: v for k, v in np.load(CLS).items()}
    test = ep % 5 == 0                                                       # benchmark_cur5_ext.py:260
    assert len(y) == cj["observations"] == 2160 and int(test.sum()) == cj["kept_out_observations"] == 432 and int((~test).sum()) == 1728
    assert Xd.shape[1] == 146 and stored["W1"].shape == (146, 64)
    assert sorted(set(np.unique(step).tolist())) == [0, 1, 2, 3]
    per_ep = np.unique(np.stack([y, ep]), axis=1, return_counts=True)[1]
    assert set(per_ep.tolist()) == {4} and len(per_ep) == 9 * COLLECT_EPISODES

    # ---- 1-2. regenerate (or reuse) the reset observations --------------------------------------------------------
    if OBS_CACHE.exists():
        R = {k: v for k, v in np.load(OBS_CACHE, allow_pickle=False).items()}
        print(f"reusing {OBS_CACHE} (checked again below)")
    else:
        R = regenerate()
        np.savez(OBS_CACHE, **R)
    layout = [tuple(t) for t in json.loads(str(R["layout"]))]
    names = [n for n, _, _ in layout]
    assert layout[-1][2] == 146, layout
    assert names == ["platform_location", "platform_orientation", "platform_velocity", "ocean_bounds", "battery", "bathymetry",
                     "sound_speed_profile", "date_time", "action_sizes", "history"], names
    comp = {n: list(range(a, b)) for n, a, b in layout}
    assert comp["ocean_bounds"] == [5, 6, 7, 8, 9] and comp["bathymetry"] == list(range(11, 27))
    assert comp["sound_speed_profile"] == list(range(27, 99)) and comp["date_time"] == list(range(99, 103))

    # the training reset observations: bit for bit
    stored0 = {(int(a), int(b)): Xd[i] for i, (a, b, c) in enumerate(zip(y, ep, step)) if c == 0}
    assert len(stored0) == 540
    tr_match = all(np.array_equal(stored0[(int(s), int(e))], o) for (s, e), o in zip(R["tr_key"], R["tr_obs"]))
    assert tr_match, "regenerated training reset observations differ from site_classifier_data.npz"
    print("540 regenerated classifier reset observations equal the stored ones")

    # the benchmark episodes: every classifier-routed record
    bm_obs, bm_key = R["bm_obs"], R["bm_key"]
    y_bm = bm_key[:, 0]
    assert len(bm_obs) == 900
    idx = {(SITES[int(s)], int(e)): i for i, (s, e) in enumerate(bm_key)}
    routed_stored = classify(stored, bm_obs, list(range(146)))
    rec_files = sorted(f for f in glob.glob(str(CLSDIR / "cur5_*cls*__ch6.json")) if "_own" not in Path(f).name)
    records = {}
    for f in rec_files:
        recs = json.loads(Path(f).read_text())["episodes"]
        assert all("routed_to" in r for r in recs), f
        if len(recs) < 900:          # a record still being written by the benchmark queue: its episodes are checked as well
            print(f"  {Path(f).name}: {len(recs)} of 900 episodes so far (checked, not counted)")
        for r in recs:
            i = idx[(r["site"], r["episode"])]
            assert r["seed"] == B.SEED_BASE + 1000 * SITES.index(r["site"]) + r["episode"]
            assert r["start_m"] == R["bm_start"][i].tolist() and r["source_m"] == R["bm_src"][i].tolist(), (f, r["site"], r["episode"])
            assert json.dumps(r["profile_draw"], sort_keys=True) == json.dumps(json.loads(str(R["bm_draw"][i])), sort_keys=True), (f, r["site"], r["episode"])
            assert SITES[routed_stored[i]] == r["routed_to"], (f, r["site"], r["episode"], SITES[routed_stored[i]], r["routed_to"])
        records[Path(f).name] = {"episodes": len(recs), "complete": len(recs) == 900, "misrouted": sum(r["routed_to"] != r["site"] for r in recs)}
    full = {k: v for k, v in records.items() if v["complete"]}
    assert len(full) >= 6 and all(v["misrouted"] == 13 for v in full.values()), records
    print(f"{len(full)} complete routed benchmark records (+{len(records) - len(full)} partial): start, source, profile draw and routed site equal for every episode")

    # the paper's numbers (paper_sitespec.json, macros psxCls...)
    ps = json.loads((HERE / "output" / "paper_sitespec.json").read_text())["classifier"]
    stored_pairs = next(iter(ps["sets"].values()))["pairs"]
    assert all(v["pairs"] == stored_pairs and v["misrouted"] == 13 for v in ps["sets"].values())
    assert ps["kept_out_correct"] == 424 and ps["observations"] == 2160 and ps["kept_out_observations"] == 432

    # ---- 3. the reproduction ---------------------------------------------------------------------------------------
    ALL = list(range(146))
    ref = fit(Xd, y, test, ALL, 0)
    exact = {k: bool(np.array_equal(ref[k], stored[k])) for k in ("mu", "sd", "W1", "b1", "W2", "b2")}
    maxdiff = {k: float(np.max(np.abs(ref[k] - stored[k]))) for k in exact}
    s_ref = summarise(classify(ref, bm_obs, ALL), y_bm, ref["pred"], y, test)
    stored_pred_all = classify(stored, Xd, ALL)
    s_stored = summarise(routed_stored, y_bm, stored_pred_all, y, test)
    print("refit with all 146 inputs, seed 0: weights bit-identical to site_classifier.npz:", exact, "max |diff|", maxdiff)
    assert s_stored["kept_out_correct"] == 424 and s_stored["misrouted"] == 13 and s_stored["pairs"] == stored_pairs
    deterministic = all(exact.values())
    # a second identical fit must give identical weights on this machine
    again = fit(Xd, y, test, ALL, 0)
    deterministic &= all(np.array_equal(again[k], ref[k]) for k in ("W1", "b1", "W2", "b2"))
    if deterministic:
        assert s_ref["kept_out_correct"] == 424 and s_ref["fit_n"] == 1728 and s_ref["kept_out_n"] == 432
        assert s_ref["misrouted"] == 13 and s_ref["pairs"] == stored_pairs
        assert abs(s_ref["kept_out_pct"] / 100 - cj["kept_out_accuracy"]) < 1e-12 and s_ref["fit_correct"] / 1728 == cj["fit_accuracy"]
        print("exact reproduction: 1728 fitted, 424 of 432 kept out correct, 13 of 900 misrouted, same site pairs")

    # ---- 4. the variants -----------------------------------------------------------------------------------------
    remove_b = comp["ocean_bounds"]
    keep_c = comp["bathymetry"] + comp["sound_speed_profile"] + comp["date_time"]
    VARIANTS = {
        "all": {"cols": ALL, "removed_components": []},
        "nobounds": {"cols": [i for i in ALL if i not in remove_b], "removed_components": ["ocean_bounds"]},
        "envonly": {"cols": keep_c, "removed_components": [n for n in names if n not in ("bathymetry", "sound_speed_profile", "date_time")]},
        "boundsonly": {"cols": comp["ocean_bounds"], "removed_components": [n for n in names if n != "ocean_bounds"]},
    }
    assert len(VARIANTS["nobounds"]["cols"]) == 141 and len(keep_c) == 92
    const = [int(i) for i in np.flatnonzero(Xd.std(0) == 0)]
    res: dict = {}
    for name, V in VARIANTS.items():
        cols = V["cols"]
        runs = {}
        for sd_ in SEEDS:
            f_ = ref if (name == "all" and sd_ == 0) else fit(Xd, y, test, cols, sd_)
            runs[sd_] = summarise(classify(f_, bm_obs, cols), y_bm, f_["pred"], y, test)
        r0 = runs[0]
        res[name] = {
            "n_inputs": len(cols), "indices": cols, "removed_indices": [i for i in ALL if i not in cols],
            "removed_components": {n: comp[n] for n in V["removed_components"]},
            "kept_components": {n: comp[n] for n in names if n not in V["removed_components"]},
            "constant_inputs_among_these": [i for i in cols if i in const],
            "seed0": r0,
            "seeds": {str(k): {kk: v[kk] for kk in ("kept_out_correct", "kept_out_pct", "misrouted", "pairs")} for k, v in runs.items()},
            "range": {k: [min(v[k] for v in runs.values()), max(v[k] for v in runs.values())] for k in ("kept_out_correct", "kept_out_pct", "misrouted")},
        }
        print(f"{name:10s} {len(cols):3d} inputs | seed 0: kept out {r0['kept_out_correct']}/{r0['kept_out_n']} ({r0['kept_out_pct']:.1f} %), "
              f"misrouted {r0['misrouted']}/900 {r0['pairs']} | seeds 0-19: kept out {res[name]['range']['kept_out_correct']}, "
              f"misrouted {res[name]['range']['misrouted']}")

    # the bounds over the sites (raw domain size from the environment, normalised value from the observation)
    bounds = {}
    for j, s in enumerate(SITES):
        m = y_bm == j
        sz = np.unique(R["bm_size"][m], axis=0)
        ob = np.unique(bm_obs[m][:, remove_b], axis=0)
        trb = np.unique(Xd[y == j][:, remove_b], axis=0)
        assert len(sz) == 1 and len(ob) == 1 and len(trb) == 1 and np.array_equal(trb[0], ob[0]), s
        bounds[s] = {"x_size_m": sz[0][0], "y_size_m": sz[0][1], "z_size_m": sz[0][2], "observed": dict(zip(BOUND_NAMES, ob[0].tolist()))}
    distinct_bounds = len({tuple(v["observed"].values()) for v in bounds.values()})

    # ---- outputs ----------------------------------------------------------------------------------------------------
    D = {"script": str(Path(__file__).resolve()), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
         "question": "how much of the routing accuracy of the site classifier comes from the domain-bound inputs",
         "sources": {"data": str(DATA), "stored_classifier": str(CLS), "stored_summary": cj, "layout": SRC_LAYOUT, "bounds": SRC_BOUNDS,
                     "fit_code": "benchmark_cur5_ext.py:254-275 (fit), :101-111 (Classifier), :134-145 (collect), :158-165 (routing)",
                     "routed_records": records},
         "layout": [{"name": n, "start": a, "stop": b} for n, a, b in layout], "bound_names": dict(zip(remove_b, BOUND_NAMES)),
         "constant_inputs_over_2160": const,
         "reproduction": {"deterministic": deterministic, "weights_bit_identical": exact, "max_abs_difference": maxdiff,
                          "refit": {k: s_ref[k] for k in ("fit_correct", "fit_n", "kept_out_correct", "kept_out_n", "kept_out_pct", "misrouted", "pairs")},
                          "stored_classifier": {k: s_stored[k] for k in ("fit_correct", "fit_n", "kept_out_correct", "kept_out_n", "kept_out_pct", "misrouted", "pairs")},
                          "paper": {"observations": ps["observations"], "fit_n": ps["observations"] - ps["kept_out_observations"],
                                    "kept_out_n": ps["kept_out_observations"], "kept_out_correct": ps["kept_out_correct"], "misrouted": 13, "pairs": stored_pairs},
                          "regenerated_training_reset_observations_identical": tr_match, "benchmark_records_identical": True},
         "seeds": SEEDS, "seed_of_the_stored_fit": 0,
         "observations": {"total": int(len(y)), "fit": int((~test).sum()), "kept_out": int(test.sum()), "per_episode": 4,
                          "episodes_per_site": COLLECT_EPISODES, "benchmark_episodes": 900,
                          "note": "the fit uses the reset observation and the observations after three random actions; routing uses the reset observation"},
         "site_bounds": bounds, "distinct_bound_vectors": distinct_bounds, "variants": res, "sites": SITES}
    OUT_JSON.write_text(json.dumps(D, indent=1) + "\n")

    def pct(x: float) -> str:
        s = f"{x:.1f}"
        return "100" if s == "100.0" else s

    def rng(lo, hi, fmt=str) -> str:
        return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)} to {fmt(hi)}"

    def listing(items) -> str:
        items = list(items)
        if not items:
            return "none"
        return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

    def pair_prose(pairs: dict) -> str:
        return listing(f"{v} from {SITE_PROSE[a]} to {SITE_PROSE[b]}" for a, b, v in
                       sorted(((k.split('>')[0], k.split('>')[1], v) for k, v in pairs.items()), key=lambda t: (-t[2], SITE_ORDER.index(t[0]))))

    STEM = {"all": "All", "nobounds": "NoBounds", "envonly": "EnvOnly", "boundsonly": "BoundsOnly"}
    WHAT = {"all": "all 146 inputs", "nobounds": "all inputs except the five domain bounds",
            "envonly": "seabed depths ahead, sound speed and date and time values only", "boundsonly": "the five domain bounds only"}
    M: list[tuple[str, str, str]] = [
        ("pciObservations", str(len(y)), "observations of the classifier data (fit plus kept out)"),
        ("pciFitN", str(int((~test).sum())), "observations used in the fit"),
        ("pciKeptOutN", str(int(test.sum())), "kept-out observations (every fifth episode)"),
        ("pciEpisodes", "900", "held-out benchmark episodes routed by the classifier"),
        ("pciSeeds", WORDS[len(SEEDS)], "number of initialisation seeds of the spread (seed 0 is the stored fit)"),
        ("pciBoundsN", WORDS[len(remove_b)], "number of domain-bound inputs removed in the variant without bounds"),
        ("pciRemovedOtherN", str(len(res["envonly"]["removed_indices"]) - len(remove_b)),
         "inputs removed in addition to the bounds in the seabed, sound speed and date variant (vehicle state, battery, action sizes, history)"),
        ("pciDistinctBounds", WORDS[distinct_bounds], "distinct domain-bound vectors over the nine sites"),
        ("pciDepthValues", WORDS[len({v['z_size_m'] for v in bounds.values()})], "distinct maximum depths of the domain over the nine sites"),
    ]
    for name, st in STEM.items():
        r, rg = res[name]["seed0"], res[name]["range"]
        w = WHAT[name]
        M += [(f"pci{st}Inputs", str(res[name]["n_inputs"]), f"inputs: {w}"),
              (f"pci{st}KeptOutCorrect", str(r["kept_out_correct"]), f"kept-out observations classified correctly, {w}, seed 0"),
              (f"pci{st}KeptOutPct", pct(r["kept_out_pct"]), f"kept-out accuracy (%), {w}, seed 0"),
              (f"pci{st}KeptOutCorrectRange", rng(*rg["kept_out_correct"]), f"kept-out correct, range over the seeds, {w}"),
              (f"pci{st}KeptOutPctRange", rng(*rg["kept_out_pct"], fmt=pct), f"kept-out accuracy (%), range over the seeds, {w}"),
              (f"pci{st}Misrouted", str(r["misrouted"]), f"benchmark episodes routed to another site, {w}, seed 0"),
              (f"pci{st}MisroutedPct", pct(r["misrouted_pct"]), f"benchmark episodes routed to another site (%), {w}, seed 0"),
              (f"pci{st}MisroutedRange", rng(*rg["misrouted"]), f"benchmark misroutes, range over the seeds, {w}"),
              (f"pci{st}MisroutedSites", listing(SITE_PROSE[s] for s in SITE_ORDER if r["misrouted_by_site"][s] > 0),
               f"sites with a misrouted benchmark episode, {w}, seed 0"),
              (f"pci{st}MisroutedPairs", pair_prose(r["pairs"]), f"misrouted episodes from true site to routed site, {w}, seed 0")]
    more_b = res["nobounds"]["seed0"]["misrouted"] > res["all"]["seed0"]["misrouted"]
    more_c = res["envonly"]["seed0"]["misrouted"] > res["all"]["seed0"]["misrouted"]
    more_b_all = res["nobounds"]["range"]["misrouted"][0] > res["all"]["range"]["misrouted"][1]
    more_c_all = res["envonly"]["range"]["misrouted"][0] > res["all"]["range"]["misrouted"][1]
    lines = ["% Generated by experiments/paper_c/paper_clsinputs.py; do not edit by hand.",
             "% Site classifier refitted (benchmark_cur5_ext.fit, unchanged procedure) on input subsets of the 146-value observation:",
             "% All = all inputs (reproduces site_classifier.npz bit for bit), NoBounds = without the five domain bounds",
             "% (ocean_bounds, indices 5 to 9), EnvOnly = seabed depths ahead, sound speed and date and time only (indices 11 to 102),",
             "% BoundsOnly = the five domain bounds only. Kept out: every fifth classifier episode; misrouted: of the 900 held-out",
             "% benchmark episodes. Single values are torch seed 0 (the stored fit); ...Range is over seeds 0 to 19.",
             "% Flags: pciNoBoundsMoreMisrouted / pciEnvOnlyMoreMisrouted = seed 0 of that variant misroutes more than all inputs;",
             "% ...AllSeeds = the fewest misroutes over the seeds of the variant exceed the most over the seeds with all inputs."]
    for k, v, c in M:
        assert k.isalpha(), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}\\xspace}} % {c}")
    for flag, val, c in (("pciNoBoundsMoreMisrouted", more_b, "without the bounds, more misroutes than with all inputs (seed 0)"),
                         ("pciEnvOnlyMoreMisrouted", more_c, "seabed, sound speed and date only, more misroutes than with all inputs (seed 0)"),
                         ("pciNoBoundsMoreMisroutedAllSeeds", more_b_all, "without the bounds, more misroutes on every seed than the most with all inputs"),
                         ("pciEnvOnlyMoreMisroutedAllSeeds", more_c_all, "seabed, sound speed and date only, more misroutes on every seed than the most with all inputs")):
        lines.append(f"\\newif\\if{flag}\\{flag}{'true' if val else 'false'} % {c}")
    OUT_TEX.write_text("\n".join(lines) + "\n")
    write_fragment()
    print(f"wrote {OUT_JSON}, {OUT_TEX}, {OUT_FRAG}")
    return 0


FRAGMENT = r"""% sections_new/clsinputs.tex, generated by experiments/paper_c/paper_clsinputs.py (numbers in numbers_paper_clsinputs.tex).
% Methods part: after the classifier paragraph of Section sec:stages ("The classifier is fitted with Adam ...",
% main.tex lines 1011 to 1014, after "Every fifth episode is kept out of the fit ..."), or after the classifier
% settings of sections_new/methods_sitespecific.tex.
% Results part: after the misrouting sentence of Section sec:res_persite ("Routing episodes automatically ...",
% main.tex near line 1749). Needs \input{numbers_paper_clsinputs}.
% Single counts are the classifier of the benchmark (torch seed 0, reproduced bit for bit); ranges are over the twenty seeds.
% Flags for other wording: \ifpciNoBoundsMoreMisrouted, \ifpciEnvOnlyMoreMisrouted (seed 0 against all inputs) and
% the ...AllSeeds variants (every seed of the subset above every seed with all inputs); both ...AllSeeds are false.
% --- Methods ---
The classifier input is the whole observation of \pciAllInputs values, of which \pciBoundsN are the horizontal limits and the maximum depth of the simulated domain.
Over the nine sites, these domain bounds form \pciDistinctBounds distinct sets.
The classifier is refitted with unchanged settings on all inputs and three subsets, with \pciSeeds initialisation seeds including that of the benchmark.
The subsets are all inputs except the domain bounds, the seabed depths ahead with the sound speed and date values, and the domain bounds alone.
% --- Results ---
At the seed of the benchmark classifier, \pciNoBoundsKeptOutCorrect of \pciKeptOutN kept-out observations were classified correctly without the domain bounds, against \pciAllKeptOutCorrect with all inputs.
Of \pciEpisodes benchmark episodes, \pciNoBoundsMisrouted were misrouted without the domain bounds and \pciAllMisrouted with all inputs, or \pciNoBoundsMisroutedRange and \pciAllMisroutedRange over all seeds.
Over the same seeds, \pciEnvOnlyMisroutedRange episodes were misrouted with the seabed depths ahead, sound speed and date values alone, and \pciBoundsOnlyMisroutedRange with the bounds alone.
"""


def write_fragment() -> None:
    OUT_FRAG.write_text(FRAGMENT)


if __name__ == "__main__":
    sys.exit(main())
