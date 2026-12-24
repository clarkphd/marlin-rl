"""Every location the Paper C scripts read from or write to, in one place.

Each location has a default inside this release, so a fresh checkout with the data archive unpacked into
experiments/paper_c/ (see README.md) runs without setting anything. Override a location with its environment
variable, for example to point at a copy of the frozen training record kept elsewhere.

  Name          Environment variable     Default                                   Holds
  CODE          -                        experiments/paper_c                       these scripts; output/ and cache/ of the archive
  SIM           MARLIN_REPO              MARLIN3 (this release)                    the simulator (src/marlin) and the training configs
  PAPER         PAPERC_PAPER             experiments/paper_c/build/paper           macro files (numbers_*.tex) written by the scripts
  FIG_OUT       PAPERC_FIG_OUT           PAPER/figures/generated                   figures and their *_numbers.json
  REFERENCE     -                        experiments/paper_c/reference/paper       the macro files, numbers JSON and text of the
                                                                                   submitted paper, for verify.py and text checks
  CACHE         PAPERC_CACHE             experiments/paper_c/cache                 sound speed estimate sets, fields, GEBCO subsets
  RECORD        MARLIN_RECORD_ROOT       experiments/paper_c/data/hex_record       the training record frozen on 22 Nov 2026
                                                                                   (<node>/results_cur5/<run>/seed_<s>/stage_*/...)
  CH6_BUILD     PAPERC_CH6_BUILD         experiments/paper_c/data/ch6_build        record of the profile-set builder, laid out as MARLIN3
                                                                                   (experiments/paper_c/cache, .../output, experiments/paper_b/cache)
  LIVE_RECORD   MARLIN_LIVE_RECORD       RECORD                                    the record as it grew (only prog3 runs use it)
  SSP_CACHE     PAPERC_SSP_CACHE         experiments/paper_c/data/ssp_cache        raw CMEMS reanalysis downloads (not in the archive)
  FORECAST      PAPERC_FORECAST          experiments/paper_c/data/forecast_check   raw forecast files (34 GB; not in the archive)
  TRACKER       PAPERC_TRACKER           experiments/paper_c/output/cur5_tracker_snapshot   the training tracker, frozen
  PYTHON        PAPERC_PYTHON            the interpreter running the script        interpreter for the scripts started as subprocesses
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


CODE = Path(__file__).resolve().parent
MARLIN3 = CODE.parents[1]
SIM = _env("MARLIN_REPO", MARLIN3)
PAPER = _env("PAPERC_PAPER", CODE / "build" / "paper")
FIG_OUT = _env("PAPERC_FIG_OUT", PAPER / "figures" / "generated")
REFERENCE = CODE / "reference" / "paper"
CACHE = _env("PAPERC_CACHE", CODE / "cache")
RECORD = _env("MARLIN_RECORD_ROOT", CODE / "data" / "hex_record")
CH6_BUILD = _env("PAPERC_CH6_BUILD", CODE / "data" / "ch6_build")
LIVE_RECORD = _env("MARLIN_LIVE_RECORD", RECORD)
SSP_CACHE = _env("PAPERC_SSP_CACHE", CODE / "data" / "ssp_cache")
FORECAST = _env("PAPERC_FORECAST", CODE / "data" / "forecast_check")
TRACKER = _env("PAPERC_TRACKER", CODE / "output" / "cur5_tracker_snapshot")
PYTHON = os.environ.get("PAPERC_PYTHON", sys.executable)
