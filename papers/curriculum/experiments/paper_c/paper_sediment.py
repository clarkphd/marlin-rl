#!/usr/bin/env python3
"""Paper C revision (20 Nov 2026), topic "sediment": the half-space values at 15 Hz against low-frequency sources.

Referee request: justify the high-frequency (10 to 100 kHz) sediment table applied at 15 Hz, and say how it changes
attenuation and critical angle against low-frequency geoacoustic values.

What is compared
----------------
* AS RUN: the four classes of marlin/ocean/sediment.py (read through output/paper_sites.json), which are rows of
  Table 2, page IV-6, of the APL-UW handbook (TR 9407, 1994). The rows were read from the scanned page on
  20 Nov 2026 (HANDBOOK below): density ratio, sound speed ratio and loss parameter delta. Decibels per wavelength
  are 40 pi log10(e) delta = 54.575 delta. The handbook takes delta from Hamilton's attenuation proportional to the
  first power of frequency, so a constant value per wavelength at 15 Hz is that law extrapolated.
* LOW-FREQUENCY values from sources that were opened (each entry of SOURCES says what was opened):
  - Kuperman (1996), Table 1 (the shelf and slope table of Jensen, Kuperman, Porter and Schmidt, cited there as its
    source): compressional ratio, density, attenuation per wavelength, shear speed and shear attenuation.
  - Zhou, Zhang and Knobles (2009), abstract: sandy seabeds, field inversions at 20 sites, 50 to 1000 Hz.
  - Wan et al. (2020): surface mud layer of about 60 % silt, 100 to 500 Hz (listed under silt and under clay).
  - Fulford (1993): Hamilton-based layered models of three shelf sediment types; the Yellow Sea central basin as a
    mud layer under 3 m thick over sand-silt-clay.

What is computed (no simulator run, no propagation model: closed forms only)
---------------------------------------------------------------------------
1. critical grazing angle arccos(1 / ratio) where the ratio exceeds one;
2. plane-wave bottom loss -20 log10 |R| of a fluid half-space with a complex sound speed (the forward-loss model of
   the handbook, Eqs. 29 to 33, and Eq. 7 of Kuperman 1996), which has no frequency dependence when the attenuation
   is given per wavelength;
3. the same for an elastic half-space (Kuperman 1996, Eqs. 8 to 10) with the shear speeds of his Table 1, and for
   a thin mud layer over a faster half-space at 15 Hz (two-interface reflection);
4. Pekeris first-mode cut-off frequency and 15 Hz cut-off depth per class at the six shelf sites, with the formula
   and inputs of paper_sites.py (c_w depth mean of the median training profile, c_b = ratio x water speed at the
   seabed), so the as-run values equal those of Table tab:sites (asserted); the three deep sites are left out;
5. order of magnitude only: attenuation of the first Pekeris mode over 10 km from the complex eigenvalue, for
   above-cut-off cases, with the as-run and the low-frequency parameters.

The last lines printed are the statements of the text as tests on the numbers.

Reads: output/paper_sites.json and, where it exists, output/paper_sediment_sensitivity.json (the propagation runs of
paper_sediment_sensitivity.py, whose macros are appended here). Writes: output/paper_sediment.json and
numbers_paper_sediment.tex (prefix \\psd).
Run: python paper_sediment.py
"""
from __future__ import annotations

import paths  # noqa: E402  (every location; see paths.py)
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = paths.PAPER
IN_JSON = HERE / "output" / "paper_sites.json"
OUT_JSON = HERE / "output" / "paper_sediment.json"
MACROS = PAPER / "numbers_paper_sediment.tex"
SENS_JSON = HERE / "output" / "paper_sediment_sensitivity.json"      # written by paper_sediment_sensitivity.py

F_HZ = 15.0
DB_PER_DELTA = 40.0 * math.pi * math.log10(math.e)      # 54.575: decibels per wavelength for a loss parameter of one
C_REF = 1500.0                                         # water sound speed of the cited tables (m/s)
RHO_W = 1.0                                            # water density of the solver input (g/cm3)
ANGLES_DEG = (5.0, 10.0, 20.0, 30.0, 45.0)
RANGE_KM = 10.0

# ── sources ───────────────────────────────────────────────────────────────────────────────────────────────────────

SOURCES = {
    "handbook": {
        "key": "aplUwHighFrequency1994",
        "ref": "APL-UW High-Frequency Ocean Environmental Acoustic Models Handbook, APL-UW TR 9407, October 1994 (DTIC ADB199453)",
        "opened": "full scan, Wayback Machine copy of apps.dtic.mil/sti/pdfs/ADB199453.pdf (capture of 18 Apr 2024); "
                  "Table 2 on page IV-6 read from the page image; pages IV-3 to IV-18 read as text",
        "quotes": [
            "Our modeling of the ocean bottom is confined to the top tens of centimeters because of the high attenuation of sound in sediments at high frequencies. (p. IV-3)",
            "The user is cautioned that the density and sound speed ratios given in this table are surficial values derived from model fitting and tend to be smaller than the bulk values reported in the literature. (p. IV-5)",
            "Long waves (relative to the average gradient in geoacoustical parameters) do not see the gradient - the effective impedance mismatch is determined by the bulk properties of the sediment. (p. IV-3)",
            "Hamilton's parameterization of alpha_2/f is reproduced below. (p. IV-9; reference 2 of the section is Hamilton, Compressional wave attenuation in marine sediments, Geophysics)",
            "Because this model does not include gradients and layering, it has no explicit frequency dependence. The loss parameter, delta, may be frequency dependent in general, but it has no such dependence in our parameterizations. (p. IV-18)",
            "10.0 <= Frequency (kHz) <= 100.0 (recommended limits, p. IV-17)",
        ],
    },
    "hamilton1972": {
        "key": "hamiltonSoundAttenuationMarine1972",
        "ref": "E. L. Hamilton, Sound Attenuation in Marine Sediments, Naval Undersea Research and Development Center, NUC TP 281, March 1972 (DTIC AD0741201)",
        "opened": "full scan, Wayback Machine copy of apps.dtic.mil/sti/pdfs/AD0741201.pdf",
        "quotes": ["attenuation in dB/unit length is approximately dependent on the first power of frequency (abstract)"],
    },
    "kuperman1996": {
        "key": "kupermanAcousticPropagationModeling1996",
        "ref": "W. A. Kuperman, Acoustic Propagation Modeling in Shallow Water, U.S. Navy Journal of Underwater Acoustics 46(4), 1055-1073, October 1996 (DTIC ADP013619)",
        "opened": "full scan, Wayback Machine copy of apps.dtic.mil/sti/pdfs/ADP013619.pdf; Table 1 (p. 1057) read from the page image",
        "quotes": [
            "The frequency regime covered here is up to a few kilohertz. (p. 1055)",
            "Table 1 summarizes some of the acoustic properties of the ocean bottom [ref. 3: Jensen, Kuperman, Porter and Schmidt, Computational Ocean Acoustics, AIP Press, 1994]. (p. 1056)",
            "Shear speeds of less than a few hundred m/s have very little effect on sound propagation. However, sediments with shear speeds greater than a few hundred m/s but still much lower than the speed of sound in water (say, up to 1000 m/s) appear to be highly absorbing because the propagation of shear waves is another degree of freedom for sound to be transmitted away from the water column. (p. 1058)",
            "For bottoms with shear wave speeds less than the speed of sound in the water column, the shear waves carry energy away from the water column. The major effect is increased attenuation at low frequencies over nonshear-supporting ocean bottoms. (p. 1067)",
        ],
    },
    "zhou2009": {
        "key": "zhouLowfrequencyGeoacousticModel2009",
        "ref": "J.-X. Zhou, X.-Z. Zhang and D. P. Knobles, Low-frequency geoacoustic model for the effective properties of sandy seabottoms, J. Acoust. Soc. Am. 125(5), 2847-2866, 2009, doi:10.1121/1.3089218",
        "opened": "abstract only (PubMed record 19425630); the attenuation law is also quoted in Wan et al. (2020), full text",
        "quotes": [
            "The resulting effective sound attenuation can be expressed by alpha(dB/m)=(0.37+/-0.01)(f/1000)^(1.80+/-0.02) for 50-1000 Hz. The corresponding average sound speed ratio at the bottom-water interface in the 50-600 Hz range is 1.061+/-0.009.",
        ],
    },
    "holmes2007": {
        "key": "holmesNonlinearFrequencydependentAttenuation2007",
        "ref": "J. D. Holmes, W. M. Carey, S. M. Dediu and W. L. Siegmann, Nonlinear frequency-dependent attenuation in sandy sediments, J. Acoust. Soc. Am. 121(5), EL218-EL222, 2007, doi:10.1121/1.2720937",
        "opened": "abstract only (PubMed record 17550206); the result is restated in Carey's ONR final report N00014-04-1-0164 (DTIC ADA558268), full text",
        "quotes": [
            "Sediment attenuation is found consistent with alpha(f) = alpha(f_o) x (f/f_o)^n, n approximately 1.8 +/- 0.2 at frequencies less than 1 kHz",
            "The accurate calculation of sound transmission in a shallow-water waveguide requires the depth-dependent sound speed, density, and frequency-dependent attenuation.",
        ],
    },
    "wan2020": {
        "key": "wanEstimatesLowFrequencySound2020",
        "ref": "L. Wan, M. Badiey, D. P. Knobles, P. S. Wilson and J. A. Goff, Estimates of Low-Frequency Sound Speed and Attenuation in a Surface Mud Layer Using Low-Order Modes, IEEE J. Ocean. Eng. 45(1), 201-211, 2020",
        "opened": "full text (local copy)",
        "quotes": [
            "the resultant sound-speed ratio at the water-sediment interface was close to unity and the sound-speed gradient was 1.8 1/s ... The estimated attenuation at 150 Hz had a mean of 0.006 dB/m and a standard deviation of 0.003 dB/m. (abstract)",
            "the mean sound-speed ratio at the water-sediment interface was 1.0004 [station SUS65] ... The inverted c1 had a mean of 1464.8 m/s ... and the mean sound-speed ratio was 0.9976 [station SUS63]. (p. 207)",
            "direct measurements made at high frequencies (i.e., larger than 5 kHz) may have little physical relevance to trying to understand the low-frequency response of a sediment. (p. 201)",
        ],
    },
    "fulford1993": {
        "key": "fulfordBroadGeoacousticAssessment1993",
        "ref": "J. K. Fulford, Broad Geoacoustic Assessment of Some Regional Areas, Naval Research Laboratory, NRL/MR/7175-93-7055, December 1993 (DTIC ADA275504)",
        "opened": "full scan (local copy)",
        "quotes": [
            "Geotechnical data collected by Booth and Winters (1989) in the Yellow Sea Basin adjacent to the Shantung Peninsula suggests that much of the central basin is covered by a Holocene mud layer less than 3 m thick. (p. 2-3)",
            "a surficial mud layer of 5 m was imposed on the model overlying a 195-m-thick layer of sand-silt-clay (p. 3)",
            "a sound speed ratio (1.04) higher than Hamiltons (1980) sand-silt-clay (1.033) and lower than silt (1.057) has been selected (p. 3)",
        ],
    },
}

# APL-UW TR 9407, Table 2 (p. IV-6), rows of the four classes at the nine sites, as read from the page image.
HANDBOOK = {
    "gravel": {"name": "Cobble, Gravel, Pebble", "mz_phi": None, "density": 2.50, "ratio": 1.80, "delta": 0.01374},
    "sand": {"name": "Medium Sand", "mz_phi": 1.5, "density": 1.845, "ratio": 1.1782, "delta": 0.01624},
    "silt": {"name": "Sandy Mud", "mz_phi": 6.0, "density": 1.149, "ratio": 0.9873, "delta": 0.00386},
    "clay": {"name": "Clay (all grades)", "mz_phi": 9.0, "density": 1.145, "ratio": 0.9800, "delta": 0.00148},
}



def handbook_regression(mz: float) -> tuple[float, float, float]:
    """Density ratio, sound speed ratio and loss parameter from the handbook regressions on mean grain size.

    Eqs. 2 and 3 (page IV-8) for 1 <= Mz < 5.3 and 5.3 <= Mz <= 9; Eq. 4 with Hamilton's attenuation of Eq. 5
    (page IV-9, 0.4556 + 0.0245 Mz dB/m/kHz for 0 <= Mz < 2.6, water at 1.528 m/ms). Used only to confirm the
    rows of Table 2 read from the scanned page; the loss parameter is checked for the sand row alone.
    """
    if mz < 5.3:
        rho = -0.0165406 * mz ** 3 + 0.2290201 * mz ** 2 - 1.1069031 * mz + 3.0455
        nu = -0.0014881 * mz ** 3 + 0.0213937 * mz ** 2 - 0.1382798 * mz + 1.3425
    else:
        rho = -0.0012973 * mz + 1.1565
        nu = -0.0024324 * mz + 1.0019
    delta = (0.4556 + 0.0245 * mz) * nu * 1.528 * math.log(10.0) / (40.0 * math.pi) if mz < 2.6 else float("nan")
    return rho, nu, delta


# Kuperman (1996), Table 1: porosity (%), density ratio, compressional ratio, compressional speed (m/s), shear speed
# (m/s; coefficient of z^0.3 with z the depth below the interface in metres, or a constant), attenuation of
# compressional and shear waves (dB per wavelength). c_w = 1500 m/s.
KUPERMAN = {
    "clay": {"density": 1.5, "ratio": 1.00, "atten": 0.2, "shear": {"below": 100.0}, "shear_atten": 1.0},
    "silt": {"density": 1.7, "ratio": 1.05, "atten": 1.0, "shear": {"coef": 80.0, "exp": 0.3}, "shear_atten": 1.5},
    "sand": {"density": 1.9, "ratio": 1.1, "atten": 0.8, "shear": {"coef": 100.0, "exp": 0.3}, "shear_atten": 2.5},
    "gravel": {"density": 2.0, "ratio": 1.2, "atten": 0.6, "shear": {"coef": 180.0, "exp": 0.3}, "shear_atten": 1.5},
    "moraine": {"density": 2.1, "ratio": 1.3, "atten": 0.4, "shear": {"const": 600.0}, "shear_atten": 1.0},
    "chalk": {"density": 2.2, "ratio": 1.6, "atten": 0.2, "shear": {"const": 1000.0}, "shear_atten": 0.5},
    "limestone": {"density": 2.4, "ratio": 2.0, "atten": 0.1, "shear": {"const": 1500.0}, "shear_atten": 0.2},
}
SHEAR_DEPTH_M = 10.0          # choice: depth below the interface at which the power-law shear speed is evaluated

# Zhou, Zhang and Knobles (2009), abstract.
ZHOU = {"ratio": 1.061, "ratio_sd": 0.009, "coef_db_m": 0.37, "exponent": 1.80, "band_hz": (50.0, 1000.0)}
# Wan et al. (2020): mud layer of the New England Mud Patch.
WAN = {"ratio_lo": 0.9976, "ratio_hi": 1.0004, "atten_db_m": 0.006, "atten_sd_db_m": 0.003, "at_hz": 150.0, "c_ms": 1466.8}
# Fulford (1993), Table 1 (water 1500 m/s): speed at the top of each model (m/s), density, attenuation (dB/m/kHz).
FULFORD = {
    "silty_clay": {"ratio": 0.988, "c_top": 1491.0, "c_base": 1497.5, "density": 1.421, "k": 0.06, "layer_m": 5.0},
    "under_mud": {"c_top": 1555.0, "density": 1.603, "k": 0.15},
    "clayey_silt": {"ratio": 1.014, "c_top": 1521.0, "density": 1.488, "k": 0.10},
    "sand_silt_clay": {"ratio": 1.040, "c_top": 1560.0, "density": 1.596, "k": 0.10},
    "yellow_sea_mud_layer_m": 3.0,
}


# ── closed forms ──────────────────────────────────────────────────────────────────────────────────────────────────

def crit(ratio: float) -> float | None:
    return math.degrees(math.acos(1.0 / ratio)) if ratio > 1.0 else None


def fluid_loss(theta_deg: float, ratio: float, density: float, atten: float) -> float:
    """Bottom loss (dB) of a fluid half-space: handbook Eqs. 29 to 33, attenuation in dB per wavelength."""
    th = math.radians(theta_deg)
    kk = (1.0 + 1j * atten / DB_PER_DELTA) / ratio
    p = cmath.sqrt(kk * kk - math.cos(th) ** 2)
    y = (density / RHO_W) * math.sin(th) / p
    return -20.0 * math.log10(abs((y - 1.0) / (y + 1.0)))


def _vert(k: complex, kx: float) -> complex:
    g = cmath.sqrt(k * k - kx * kx)
    return g if g.imag >= 0 else -g


def elastic_loss(theta_deg: float, cp: float, cs: float, density: float, atten_p: float, atten_s: float) -> float:
    """Bottom loss (dB) of an elastic half-space: Kuperman (1996), Eqs. 8 to 10 (water 1500 m/s, any frequency)."""
    w = 2.0 * math.pi
    k1 = w / C_REF
    kx = k1 * math.cos(math.radians(theta_deg))
    kp = (w / cp) * (1.0 + 1j * atten_p / DB_PER_DELTA)
    ks = (w / cs) * (1.0 + 1j * atten_s / DB_PER_DELTA)
    z1 = RHO_W * w / (k1 * math.sin(math.radians(theta_deg)))
    zp = density * w / _vert(kp, kx)
    zs = density * w / _vert(ks, kx)
    cos2 = 2.0 * kx * kx / (ks * ks) - 1.0
    zt = zp * cos2 * cos2 + zs * (1.0 - cos2 * cos2)
    return -20.0 * math.log10(abs((zt - z1) / (zt + z1)))


def layer_loss(theta_deg: float, f: float, d: float, c2: float, rho2: float, a2: float, c3: float, rho3: float, a3: float) -> float:
    """Bottom loss (dB) of a fluid layer of thickness d over a fluid half-space (attenuations in dB per wavelength)."""
    w = 2.0 * math.pi * f
    k1 = w / C_REF
    kx = k1 * math.cos(math.radians(theta_deg))
    g1 = k1 * math.sin(math.radians(theta_deg))
    g2 = _vert((w / c2) * (1.0 + 1j * a2 / DB_PER_DELTA), kx)
    g3 = _vert((w / c3) * (1.0 + 1j * a3 / DB_PER_DELTA), kx)
    z1, z2, z3 = RHO_W / g1, rho2 / g2, rho3 / g3
    r12, r23 = (z2 - z1) / (z2 + z1), (z3 - z2) / (z3 + z2)
    e = cmath.exp(2j * g2 * d)
    return -20.0 * math.log10(abs((r12 + r23 * e) / (1.0 + r12 * r23 * e)))


def cutoff(c_w: float, c_seabed: float, ratio: float, depths: dict) -> dict:
    """Pekeris first-mode cut-off as in paper_sites.pekeris: c_b = ratio x water speed at the seabed."""
    c_b = ratio * c_seabed
    e = {"ratio": ratio, "c_b": c_b, "trapped": bool(ratio > 1.0 and c_b > c_w)}
    if e["trapped"]:
        root = math.sqrt(1.0 - (c_w / c_b) ** 2)
        h15 = c_w / (4.0 * F_HZ * root)
        e.update({"f1_hz_at_median_depth": c_w / (4.0 * depths["median"] * root),
                  "f1_hz_at_shallowest": c_w / (4.0 * depths["min"] * root),
                  "f1_hz_at_deepest": c_w / (4.0 * depths["max"] * root),
                  "cutoff_depth_m_at_15hz": h15})
        e["side_at_15hz"] = ("above at every depth" if depths["min"] > h15 else
                             "below at every depth" if depths["max"] <= h15 else
                             "above at the median depth" if depths["median"] > h15 else "below at the median depth")
        e["median_depth_above_cutoff"] = bool(depths["median"] > h15)
    else:
        e["side_at_15hz"] = "no trapped mode at any depth"
        e["median_depth_above_cutoff"] = False
    return e


def mode_one(f: float, h: float, c_w: float, c_b: float, density: float, atten: float) -> dict | None:
    """First mode of a Pekeris waveguide with a lossy bottom: complex horizontal wavenumber and loss over range.

    Pressure-release surface, isovelocity water (c_w, RHO_W), half-space (c_b, density, attenuation in dB per
    wavelength). Characteristic equation tan(kz h) = -(rho_b kz) / (rho_w gamma), gamma = sqrt(kr^2 - k_b^2).
    The real root is bracketed for kz h between pi/2 and pi, then moved to the complex root by a secant iteration.
    """
    k1, k2r = 2.0 * math.pi * f / c_w, 2.0 * math.pi * f / c_b
    if c_b <= c_w or math.sqrt(k1 * k1 - k2r * k2r) * h <= math.pi / 2.0:
        return None
    m = density / RHO_W

    def g_real(x: float) -> float:
        kz = x / h
        return math.tan(x) + m * kz / math.sqrt(k1 * k1 - kz * kz - k2r * k2r)

    lo, hi = math.pi / 2.0 + 1e-9, min(math.pi, math.sqrt(k1 * k1 - k2r * k2r) * h) - 1e-9
    assert g_real(lo) < 0 < g_real(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g_real(mid) < 0 else (lo, mid)
    kz0 = 0.5 * (lo + hi) / h
    kr0 = math.sqrt(k1 * k1 - kz0 * kz0)
    k2 = k2r * (1.0 + 1j * atten / DB_PER_DELTA)

    def g(kr: complex) -> complex:
        kz = cmath.sqrt(k1 * k1 - kr * kr)
        gam = cmath.sqrt(kr * kr - k2 * k2)
        gam = gam if gam.real >= 0 else -gam
        return cmath.sin(kz * h) * gam + m * kz * cmath.cos(kz * h)

    a, b = complex(kr0), complex(kr0) + 1e-7j
    ga, gb = g(a), g(b)
    for _ in range(100):
        if gb == ga:
            break
        a, b, ga = b, b - gb * (b - a) / (gb - ga), gb
        gb = g(b)
        if abs(b - a) < 1e-15:
            break
    kr = b
    assert kr.imag > 0 and abs(g(kr)) < 1e-9 * abs(k1), (kr, g(kr))
    # first-order check: loss = delta k_b^2 / kr x share of the mode energy in the bottom
    gam0 = math.sqrt(kr0 * kr0 - k2r * k2r)
    bottom = math.sin(kz0 * h) ** 2 / (2.0 * gam0 * m)
    water = (h / 2.0 - math.sin(2.0 * kz0 * h) / (4.0 * kz0)) / 1.0
    first = (atten / DB_PER_DELTA) * k2r * k2r / kr0 * bottom / (bottom + water)
    db_km = 20.0 * math.log10(math.e) * kr.imag * 1000.0
    return {"kr_real": kr.real, "kr_imag": kr.imag, "loss_db_per_km": db_km, "loss_db_per_10km": db_km * RANGE_KM,
            "first_order_db_per_10km": 20.0 * math.log10(math.e) * first * 1000.0 * RANGE_KM,
            "grazing_angle_deg": math.degrees(math.asin(kz0 / k1)), "f1_hz": c_w / (4.0 * h * math.sqrt(1.0 - (c_w / c_b) ** 2))}


def zhou_db_per_wavelength(f: float) -> float:
    """Zhou et al. (2009) attenuation in dB per wavelength at frequency f (Hz); the fit holds from 50 to 1000 Hz."""
    return ZHOU["coef_db_m"] * (f / 1000.0) ** ZHOU["exponent"] * ZHOU["ratio"] * C_REF / f


def shear_speed(spec: dict) -> float:
    if "const" in spec:
        return spec["const"]
    if "below" in spec:
        return spec["below"]
    return spec["coef"] * SHEAR_DEPTH_M ** spec["exp"]


# ── assembly ──────────────────────────────────────────────────────────────────────────────────────────────────────

def main(quiet: bool = False) -> int:
    sites = json.loads(IN_JSON.read_text())["sites"]
    res: dict = {"generated_by": "experiments/paper_c/paper_sediment.py", "frequency_hz": F_HZ, "sources": SOURCES,
                 "db_per_wavelength_per_unit_loss_parameter": DB_PER_DELTA}

    # 1. the classes as run, against the handbook rows
    run: dict = {}
    for s in sites.values():
        for c in s["sediment"]:
            run.setdefault(c["class"], {"ratio": c["ratio"], "density": c["density_g_cm3"],
                                        "atten": c["attenuation_db_per_wavelength"], "hfeva_code": c["hfeva_code"],
                                        "hfeva_name": c["hfeva_name"]})
    assert set(run) == set(HANDBOOK), run.keys()
    chk = {}
    for k, hb in HANDBOOK.items():
        a_hb = DB_PER_DELTA * hb["delta"]
        chk[k] = {"handbook_row": hb["name"], "handbook_mean_grain_size_phi": hb["mz_phi"],
                  "ratio_handbook": hb["ratio"], "ratio_as_run": run[k]["ratio"],
                  "density_handbook": hb["density"], "density_as_run": run[k]["density"],
                  "loss_parameter_handbook": hb["delta"], "atten_from_handbook_db_per_wavelength": a_hb,
                  "atten_as_run_db_per_wavelength": run[k]["atten"], "atten_difference": run[k]["atten"] - a_hb,
                  "ratio_and_density_equal": bool(abs(hb["ratio"] - run[k]["ratio"]) < 5e-5 and abs(hb["density"] - run[k]["density"]) < 5e-4),
                  "atten_equal_to_three_decimals": bool(abs(run[k]["atten"] - a_hb) < 5e-4)}
    for k in ("sand", "silt", "clay"):                               # the scanned rows against the handbook regressions
        rho, nu, delta = handbook_regression(HANDBOOK[k]["mz_phi"])
        assert abs(rho - HANDBOOK[k]["density"]) < 6e-4 and abs(nu - HANDBOOK[k]["ratio"]) < 6e-5, (k, rho, nu)
        chk[k]["row_equals_handbook_regression"] = True
        if k == "sand":
            assert abs(delta - HANDBOOK[k]["delta"]) < 6e-6, delta
            chk[k]["hamilton_db_per_m_per_khz"] = 0.4556 + 0.0245 * HANDBOOK[k]["mz_phi"]
    chk["gravel"]["row_equals_handbook_regression"] = None            # no grain size given for this row
    res["as_run_against_handbook"] = chk
    for a in ANGLES_DEG:                                              # the elastic form tends to the fluid form as the shear speed vanishes
        assert abs(elastic_loss(a, 1.2 * C_REF, 0.5, 2.0, 0.6, 0.0) - fluid_loss(a, 1.2, 2.0, 0.6)) < 1e-3, a

    # 2. parameter sets per class: as run and low-frequency
    zh50, zh15 = zhou_db_per_wavelength(50.0), zhou_db_per_wavelength(F_HZ)
    wan_a = WAN["atten_db_m"] * WAN["c_ms"] / WAN["at_hz"]
    ful = {k: v["k"] * v["c_top"] / 1000.0 for k, v in FULFORD.items() if isinstance(v, dict)}
    sets = {
        "gravel": [
            {"id": "as_run", "source": "handbook", **run["gravel"]},
            {"id": "kuperman_gravel", "source": "kuperman1996", **{q: KUPERMAN["gravel"][q] for q in ("ratio", "density", "atten")},
             "shear_ms": shear_speed(KUPERMAN["gravel"]["shear"]), "shear_atten": KUPERMAN["gravel"]["shear_atten"]},
            {"id": "kuperman_chalk", "source": "kuperman1996", **{q: KUPERMAN["chalk"][q] for q in ("ratio", "density", "atten")},
             "shear_ms": shear_speed(KUPERMAN["chalk"]["shear"]), "shear_atten": KUPERMAN["chalk"]["shear_atten"],
             "note": "consolidated rock, the tabulated type nearest in compressional speed to the as-run gravel class"},
        ],
        "sand": [
            {"id": "as_run", "source": "handbook", **run["sand"]},
            {"id": "kuperman_sand", "source": "kuperman1996", **{q: KUPERMAN["sand"][q] for q in ("ratio", "density", "atten")},
             "shear_ms": shear_speed(KUPERMAN["sand"]["shear"]), "shear_atten": KUPERMAN["sand"]["shear_atten"]},
            {"id": "zhou_sand", "source": "zhou2009", "ratio": ZHOU["ratio"], "density": KUPERMAN["sand"]["density"], "atten": zh50,
             "atten_at_15hz_extrapolated": zh15, "note": "density not in the abstract: Kuperman's sand value; attenuation at 50 Hz, the lower limit of the fit"},
            {"id": "zhou_sand_lo", "source": "zhou2009", "ratio": ZHOU["ratio"] - ZHOU["ratio_sd"], "density": KUPERMAN["sand"]["density"], "atten": zh50},
            {"id": "zhou_sand_hi", "source": "zhou2009", "ratio": ZHOU["ratio"] + ZHOU["ratio_sd"], "density": KUPERMAN["sand"]["density"], "atten": zh50},
        ],
        "silt": [
            {"id": "as_run", "source": "handbook", **run["silt"]},
            {"id": "kuperman_silt", "source": "kuperman1996", **{q: KUPERMAN["silt"][q] for q in ("ratio", "density", "atten")},
             "shear_ms": shear_speed(KUPERMAN["silt"]["shear"]), "shear_atten": KUPERMAN["silt"]["shear_atten"]},
            {"id": "fulford_sand_silt_clay", "source": "fulford1993", "ratio": FULFORD["sand_silt_clay"]["ratio"],
             "density": FULFORD["sand_silt_clay"]["density"], "atten": ful["sand_silt_clay"]},
            {"id": "fulford_clayey_silt", "source": "fulford1993", "ratio": FULFORD["clayey_silt"]["ratio"],
             "density": FULFORD["clayey_silt"]["density"], "atten": ful["clayey_silt"]},
            # the mud of Wan et al. is about 60 % silt, 30 % sand and 10 % clay: it is listed under silt and under clay
            {"id": "wan_mud_lo", "source": "wan2020", "ratio": WAN["ratio_lo"], "density": FULFORD["silty_clay"]["density"], "atten": wan_a,
             "note": "density not taken from the paper: Fulford's silty clay value"},
            {"id": "wan_mud_hi", "source": "wan2020", "ratio": WAN["ratio_hi"], "density": FULFORD["silty_clay"]["density"], "atten": wan_a},
        ],
        "clay": [
            {"id": "as_run", "source": "handbook", **run["clay"]},
            {"id": "kuperman_clay", "source": "kuperman1996", **{q: KUPERMAN["clay"][q] for q in ("ratio", "density", "atten")},
             "shear_ms_below": KUPERMAN["clay"]["shear"]["below"], "shear_atten": KUPERMAN["clay"]["shear_atten"]},
            {"id": "fulford_silty_clay", "source": "fulford1993", "ratio": FULFORD["silty_clay"]["ratio"],
             "density": FULFORD["silty_clay"]["density"], "atten": ful["silty_clay"]},
            {"id": "wan_mud_lo", "source": "wan2020", "ratio": WAN["ratio_lo"], "density": FULFORD["silty_clay"]["density"], "atten": wan_a,
             "note": "density not taken from the paper: Fulford's silty clay value"},
            {"id": "wan_mud_hi", "source": "wan2020", "ratio": WAN["ratio_hi"], "density": FULFORD["silty_clay"]["density"], "atten": wan_a},
        ],
    }
    for cls, L in sets.items():
        for p in L:
            p["critical_angle_deg"] = crit(p["ratio"])
            p["fluid_bottom_loss_db"] = {f"{a:g}": fluid_loss(a, p["ratio"], p["density"], p["atten"]) for a in ANGLES_DEG}
            if "shear_ms" in p:
                p["elastic_bottom_loss_db"] = {f"{a:g}": elastic_loss(a, p["ratio"] * C_REF, p["shear_ms"], p["density"],
                                                                      p["atten"], p["shear_atten"]) for a in ANGLES_DEG}
    # the as-run gravel class with the shear speed of each tabulated coarse or consolidated type (compressional values as run)
    g = run["gravel"]
    res["gravel_as_run_with_shear"] = {
        nm: {"shear_ms": shear_speed(KUPERMAN[nm]["shear"]), "shear_atten": KUPERMAN[nm]["shear_atten"],
             "bottom_loss_db": {f"{a:g}": elastic_loss(a, g["ratio"] * C_REF, shear_speed(KUPERMAN[nm]["shear"]), g["density"],
                                                       g["atten"], KUPERMAN[nm]["shear_atten"]) for a in ANGLES_DEG}}
        for nm in ("gravel", "moraine", "chalk")}
    res["gravel_as_run_shear_depth_sensitivity"] = {
        f"{z:g}": {"shear_ms": 180.0 * z ** 0.3,
                   "bottom_loss_db": {f"{a:g}": elastic_loss(a, g["ratio"] * C_REF, 180.0 * z ** 0.3, g["density"], g["atten"],
                                                             KUPERMAN["gravel"]["shear_atten"]) for a in ANGLES_DEG}}
        for z in (1.0, 3.0, 10.0, 30.0, 100.0)}
    res["parameter_sets"] = sets
    res["attenuation_sand"] = {
        "as_run_db_per_wavelength": run["sand"]["atten"],
        "as_run_db_per_m_at_15hz": run["sand"]["atten"] * F_HZ / (run["sand"]["ratio"] * C_REF),
        "zhou_db_per_wavelength_at_50hz": zh50, "zhou_db_per_wavelength_at_15hz_extrapolated": zh15,
        "as_run_over_zhou_at_50hz": run["sand"]["atten"] / zh50, "as_run_over_zhou_at_15hz_extrapolated": run["sand"]["atten"] / zh15,
        "kuperman_db_per_wavelength": KUPERMAN["sand"]["atten"], "zhou_fit_band_hz": ZHOU["band_hz"]}
    res["attenuation_sand"]["as_run_over_zhou_db_per_m_at_50hz"] = (run["sand"]["atten"] * 50.0 / (run["sand"]["ratio"] * C_REF)) / (
        ZHOU["coef_db_m"] * (50.0 / 1000.0) ** ZHOU["exponent"])
    res["attenuation_sand"]["as_run_above_kuperman_pct"] = 100.0 * (run["sand"]["atten"] / KUPERMAN["sand"]["atten"] - 1.0)
    res["clay_half_space_min_loss_db"] = {f"{a:g}": min(fluid_loss(a, p["ratio"], p["density"], p["atten"]) for p in sets["clay"]) for a in (5.0, 10.0)}
    res["attenuation_mud"] = {"as_run_clay_db_per_wavelength": run["clay"]["atten"], "as_run_silt_db_per_wavelength": run["silt"]["atten"],
                              "wan_db_per_wavelength_at_150hz": wan_a, "fulford_silty_clay_db_per_wavelength": ful["silty_clay"],
                              "kuperman_clay_db_per_wavelength": KUPERMAN["clay"]["atten"]}

    # 3. thin mud layer over faster sediment at 15 Hz (Fulford's silty-clay model, gradient below the layer left out)
    sc, um = FULFORD["silty_clay"], FULFORD["under_mud"]
    c_mud = 0.5 * (sc["c_top"] + sc["c_base"])
    lay = {"mud_speed_ms": c_mud, "mud_density": sc["density"], "substrate_speed_ms": um["c_top"], "substrate_density": um["density"],
           "substrate_ratio": um["c_top"] / C_REF, "substrate_critical_angle_deg": crit(um["c_top"] / C_REF),
           "wavelength_in_mud_m": c_mud / F_HZ, "by_thickness": {}}
    for d in (FULFORD["yellow_sea_mud_layer_m"], sc["layer_m"]):
        lay["by_thickness"][f"{d:g}"] = {f"{a:g}": layer_loss(a, F_HZ, d, c_mud, sc["density"], sc["k"] * c_mud / 1000.0,
                                                               um["c_top"], um["density"], um["k"] * um["c_top"] / 1000.0) for a in ANGLES_DEG}
    lay["clay_half_space_as_run"] = sets["clay"][0]["fluid_bottom_loss_db"]
    res["mud_layer_over_sand_silt_clay"] = lay

    # 4. Pekeris cut-off per site and class
    cut: dict = {}
    for key, s in sites.items():
        if s["depth_m"]["median"] > 1000.0:      # the Pekeris form does not describe a refracting 5 km column
            continue
        cut[key] = {"name": s["name"], "depth_m": s["depth_m"], "c_w": s["c_w"], "c_at_seabed": s["c_at_seabed"], "classes": {}}
        for c in s["sediment"]:
            rows = {}
            for p in sets[c["class"]]:
                rows[p["id"]] = cutoff(s["c_w"], s["c_at_seabed"], p["ratio"], s["depth_m"])
            a = rows["as_run"]
            assert a["trapped"] == c["trapped"], (key, c["class"])
            if a["trapped"]:                                     # the as-run values are those of Table tab:sites
                assert abs(a["f1_hz_at_median_depth"] - c["f1_hz_at_median_depth"]) < 1e-9
                assert abs(a["cutoff_depth_m_at_15hz"] - c["cutoff_depth_m_at_15hz"]) < 1e-9
            cut[key]["classes"][c["class"]] = {"area_pct": c["area_pct"], "sets": rows}
    res["cutoff"] = cut

    # 5. first-mode loss over 10 km, order of magnitude, at the median depth of the three sites above the cut-off as run
    modes: dict = {}
    for key, cls in (("grand_banks", "sand"), ("celtic_sea", "sand"), ("celtic_sea", "gravel"), ("nw_australia", "gravel"), ("yellow_sea", "sand")):
        s = sites[key]
        rows = {}
        for p in sets[cls]:
            cases = {"": p["atten"]}
            if p["id"] == "zhou_sand":
                cases["_15hz_extrapolated"] = p["atten_at_15hz_extrapolated"]
            if p["id"] == "as_run" and cls == "sand":
                cases["_with_zhou_attenuation"] = zh50            # ratio and density as run, attenuation alone changed
            for tag, att in cases.items():
                rows[p["id"] + tag] = mode_one(F_HZ, s["depth_m"]["median"], s["c_w"], p["ratio"] * s["c_at_seabed"], p["density"], att)
        modes[f"{key}:{cls}"] = {"depth_m": s["depth_m"]["median"], "sets": rows}
    res["first_mode_loss"] = modes

    res["claims"] = claims(res, sites)
    OUT_JSON.write_text(json.dumps(res, indent=1))
    write_macros(res, sites)
    if not quiet:
        report(res)
    return 0 if all(res["claims"].values()) else 1


def claims(res: dict, sites: dict) -> dict:
    C, P = res["cutoff"], res["parameter_sets"]
    by = lambda cls: {p["id"]: p for p in P[cls]}                                            # noqa: E731
    c: dict = {}
    c["ratio and density of the four classes as run equal the handbook rows"] = all(v["ratio_and_density_equal"] for v in res["as_run_against_handbook"].values())
    c["attenuation as run equals 54.575 x the handbook loss parameter to three decimals for sand, silt and clay"] = all(
        res["as_run_against_handbook"][k]["atten_equal_to_three_decimals"] for k in ("sand", "silt", "clay"))
    c["gravel: attenuation as run 0.002 dB per wavelength below the handbook value"] = abs(res["as_run_against_handbook"]["gravel"]["atten_difference"] + 0.002) < 5e-4
    c["sand and gravel: every low-frequency ratio is below the as-run ratio and above one"] = all(
        1.0 < p["ratio"] < P[k][0]["ratio"] for k in ("sand", "gravel") for p in P[k][1:] if p["id"] != "kuperman_chalk")
    c["clay: every low-frequency ratio is at or below 1.0004; no trapped mode at the Yellow Sea or North-west Australia for any"] = all(
        p["ratio"] <= 1.0004 for p in P["clay"]) and not any(r["trapped"] for k in ("yellow_sea", "nw_australia") for r in C[k]["classes"]["clay"]["sets"].values())
    c["silt: low-frequency ratios on both sides of one; no trapped mode at 15 Hz at any Persian Gulf or Yellow Sea depth for each"] = all(
        r["side_at_15hz"] in ("below at every depth", "no trapped mode at any depth") for k in ("persian_gulf", "yellow_sea")
        for r in C[k]["classes"]["silt"]["sets"].values()) and min(p["ratio"] for p in P["silt"][1:]) < 1.0 < max(p["ratio"] for p in P["silt"][1:])
    gb = C["grand_banks"]["classes"]["sand"]["sets"]
    c["Grand Banks: above the cut-off at every depth as run, at the median depth for ratio 1.1, below at every depth for ratio 1.061"] = (
        gb["as_run"]["side_at_15hz"] == "above at every depth" and gb["kuperman_sand"]["side_at_15hz"] == "above at the median depth"
        and gb["zhou_sand"]["side_at_15hz"] == "below at every depth")
    ys = C["yellow_sea"]["classes"]["sand"]["sets"]
    c["Yellow Sea sand: above the cut-off at every depth as run and for ratio 1.1, below at every depth for ratio 1.061"] = (
        ys["as_run"]["side_at_15hz"] == ys["kuperman_sand"]["side_at_15hz"] == "above at every depth" and ys["zhou_sand"]["side_at_15hz"] == "below at every depth")
    ns = C["north_sea"]["classes"]["sand"]["sets"]
    c["North Sea: median depth below the cut-off for every sand ratio"] = not any(r["median_depth_above_cutoff"] for r in ns.values())
    c["Celtic Sea: above the cut-off at every depth for every sand and gravel set"] = all(
        r["side_at_15hz"] == "above at every depth" for k in ("sand", "gravel") for r in C["celtic_sea"]["classes"][k]["sets"].values())
    c["North-west Australia gravel: median depth above the cut-off for every gravel set"] = all(
        r["median_depth_above_cutoff"] for r in C["nw_australia"]["classes"]["gravel"]["sets"].values())
    a = res["attenuation_sand"]
    c["sand: as-run attenuation over ten times the field-derived value at 50 Hz"] = a["as_run_over_zhou_at_50hz"] > 10.0
    g = by("gravel")
    c["silt: loss at 10 degrees below the as-run value in every low-frequency set, and under a quarter of it where the ratio exceeds 1.01"] = (
        all(p_["fluid_bottom_loss_db"]["10"] < P["silt"][0]["fluid_bottom_loss_db"]["10"] for p_ in P["silt"][1:])
        and all(p_["fluid_bottom_loss_db"]["10"] < 0.25 * P["silt"][0]["fluid_bottom_loss_db"]["10"] for p_ in P["silt"][1:] if p_["ratio"] > 1.01))
    c["gravel: critical angle as run over 20 degrees above the low-frequency table value"] = g["as_run"]["critical_angle_deg"] - g["kuperman_gravel"]["critical_angle_deg"] > 20.0
    gs = res["gravel_as_run_with_shear"]
    c["gravel as run with shear (359 to 1000 m/s): bottom loss at 10 and 20 degrees above the fluid value"] = all(
        gs[nm]["bottom_loss_db"][a_] > g["as_run"]["fluid_bottom_loss_db"][a_] for nm in gs for a_ in ("10", "20"))
    c["gravel as run with the power-law shear speed read 1 to 100 m below the interface: loss above the fluid value at every angle"] = all(
        v["bottom_loss_db"][a_] > g["as_run"]["fluid_bottom_loss_db"][a_] for v in res["gravel_as_run_shear_depth_sensitivity"].values() for a_ in v["bottom_loss_db"])
    lay = res["mud_layer_over_sand_silt_clay"]
    c["3 m mud over sand-silt-clay at 15 Hz: bottom loss at 5 and 10 degrees under 1 dB, against over 8 dB for the clay half-space"] = all(
        lay["by_thickness"]["3"][a_] < 1.0 and lay["clay_half_space_as_run"][a_] > 8.0 for a_ in ("5", "10"))
    m = res["first_mode_loss"]
    c["first-mode loss: complex root within a factor of two of the first-order estimate where loss is under 20 dB per 10 km"] = all(
        0.5 < r["loss_db_per_10km"] / r["first_order_db_per_10km"] < 2.0 for v in m.values() for r in v["sets"].values()
        if r and r["loss_db_per_10km"] < 20.0)
    return c


# ── macros ────────────────────────────────────────────────────────────────────────────────────────────────────────

def num(v: float, d: int = 0) -> str:
    s = f"{v:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def write_macros(res: dict, sites: dict) -> None:
    L = ["% generated by experiments/paper_c/paper_sediment.py; do not edit",
         "% half-space sediment values as run (APL-UW TR 9407, Table 2) against low-frequency values from opened sources"]
    names: set = set()

    def add(name: str, value: str, comment: str = "") -> None:
        assert name.isalpha() and name not in names, name
        names.add(name)
        L.append(f"\\newcommand{{\\psd{name}}}{{{value}\\xspace}}" + (f"  % {comment}" if comment else ""))

    P, C, M = res["parameter_sets"], res["cutoff"], res["first_mode_loss"]
    by = lambda cls: {p["id"]: p for p in P[cls]}                                            # noqa: E731
    g, s, si, cl = by("gravel"), by("sand"), by("silt"), by("clay")
    hb = res["as_run_against_handbook"]

    L.append("% handbook (APL-UW TR 9407): range of validity and the rows of the four classes")
    add("BookFreqLo", "10", "lower limit of the handbook models (kHz)")
    add("BookFreqHi", "100", "upper limit of the handbook models (kHz)")
    add("DbPerLoss", num(DB_PER_DELTA, 3), "decibels per wavelength for a loss parameter of one (40 pi log10 e)")
    for k, K in (("gravel", "Gravel"), ("sand", "Sand"), ("silt", "Silt"), ("clay", "Clay")):
        add(f"Book{K}Loss", f"{hb[k]['loss_parameter_handbook']:.5f}", f"{k}: handbook loss parameter (row {hb[k]['handbook_row']})")
        add(f"Book{K}Atten", num(hb[k]["atten_from_handbook_db_per_wavelength"], 3), "the same in dB per wavelength")
    add("DecadesBelowBook", num(math.log10(10_000.0 / F_HZ), 1), "decades of frequency between 15 Hz and the 10 kHz lower limit of the handbook")

    L.append("% critical grazing angle (degrees): arccos of the inverse sound speed ratio")
    add("CritGravelRun", num(g["as_run"]["critical_angle_deg"]), "gravel as run (ratio 1.80)")
    add("CritSandRun", num(s["as_run"]["critical_angle_deg"]), "sand as run (ratio 1.178)")
    add("CritGravelTable", num(g["kuperman_gravel"]["critical_angle_deg"]), "gravel, low-frequency table (ratio 1.2)")
    add("CritSandTable", num(s["kuperman_sand"]["critical_angle_deg"]), "sand, low-frequency table (ratio 1.1)")
    add("CritSandField", num(s["zhou_sand"]["critical_angle_deg"]), "sand, field inversions at 50 to 600 Hz (ratio 1.061)")

    L.append("% low-frequency values: table of Kuperman (1996) = Jensen et al.; field inversions of Zhou et al. (2009); mud of Wan et al. (2020)")
    for k, K, p in (("gravel", "Gravel", g["kuperman_gravel"]), ("sand", "Sand", s["kuperman_sand"]), ("silt", "Silt", si["kuperman_silt"]), ("clay", "Clay", cl["kuperman_clay"])):
        add(f"Table{K}Ratio", num(p["ratio"], 1 if k in ("gravel", "sand") else 2), f"{k}: sound speed ratio, low-frequency table (digits as printed there)")
        add(f"Table{K}Density", num(p["density"], 1), "density (g/cm3)")
        add(f"Table{K}Atten", num(p["atten"], 1), "attenuation (dB per wavelength)")
    add("TableGravelShear", num(g["kuperman_gravel"]["shear_ms"]), f"gravel: shear speed 180 z^0.3 at {SHEAR_DEPTH_M:g} m below the interface (m/s)")
    add("TableSandShear", num(s["kuperman_sand"]["shear_ms"]), f"sand: shear speed 100 z^0.3 at {SHEAR_DEPTH_M:g} m (m/s)")
    add("TableSiltShear", num(si["kuperman_silt"]["shear_ms"]), f"silt: shear speed 80 z^0.3 at {SHEAR_DEPTH_M:g} m (m/s)")
    add("TableClayShear", "100", "clay: shear speed below this value (m/s)")
    add("TableChalkShear", num(KUPERMAN["chalk"]["shear"]["const"]), "chalk: shear speed (m/s)")
    add("TableChalkSpeed", num(KUPERMAN["chalk"]["ratio"] * C_REF), "chalk: compressional speed (m/s)")
    add("GravelRunSpeed", num(g["as_run"]["ratio"] * C_REF), "gravel as run: compressional speed for 1500 m/s water (m/s)")
    add("ShearDepth", num(SHEAR_DEPTH_M), "depth below the interface at which the tabulated shear speeds are evaluated (m)")
    add("FieldSandRatio", num(ZHOU["ratio"], 3), "sand: mean ratio at the interface from field inversions, 50 to 600 Hz")
    add("FieldSandRatioSd", num(ZHOU["ratio_sd"], 3), "standard deviation quoted with it")
    add("FieldSandExponent", num(ZHOU["exponent"], 2), "sand: exponent of frequency in the field-derived attenuation (dB/m)")
    add("FieldSandBandLo", num(ZHOU["band_hz"][0]), "lower limit of that fit (Hz)")
    add("FieldSandBandHi", num(ZHOU["band_hz"][1]), "upper limit of that fit (Hz)")
    add("FieldSandRatioBandHi", "600", "upper limit of the band of the field-derived ratio (Hz)")
    add("SandAttenFactorPerMetre", num(res["attenuation_sand"]["as_run_over_zhou_db_per_m_at_50hz"]), "the same comparison in dB per metre at 50 Hz (the wavelengths differ)")
    add("SandAttenAboveTable", num(res["attenuation_sand"]["as_run_above_kuperman_pct"]), "sand attenuation as run above the low-frequency table value (%)")
    A = res["attenuation_sand"]
    add("FieldSandAtten", num(A["zhou_db_per_wavelength_at_50hz"], 3), "sand: field-derived attenuation at 50 Hz (dB per wavelength)")
    add("FieldSandAttenFactor", num(A["as_run_over_zhou_at_50hz"]), "as-run sand attenuation over the field-derived value at 50 Hz")
    add("FieldSandAttenFifteen", num(A["zhou_db_per_wavelength_at_15hz_extrapolated"], 3), "the fit extrapolated to 15 Hz, outside its band (dB per wavelength)")
    add("FieldSandAttenFactorFifteen", num(A["as_run_over_zhou_at_15hz_extrapolated"]), "as-run over the extrapolated value at 15 Hz")
    add("MudRatioLo", num(WAN["ratio_lo"], 3), "mud layer, 100 to 500 Hz: lower of the two interface ratios")
    add("MudRatioHi", num(WAN["ratio_hi"], 3), "upper of the two")
    add("MudAtten", num(res["attenuation_mud"]["wan_db_per_wavelength_at_150hz"], 2), "mud layer: attenuation at 150 Hz (dB per wavelength)")
    add("ClayRatioLo", num(min(p["ratio"] for p in P["clay"][1:]), 3), "clay and mud: lowest low-frequency ratio")
    add("ClayRatioHi", num(max(p["ratio"] for p in P["clay"][1:]), 3), "clay and mud: highest low-frequency ratio")
    add("SiltRatioLo", num(min(p["ratio"] for p in P["silt"][1:]), 3), "silt, silt mixtures and silty mud: lowest low-frequency ratio")
    add("SiltRatioHi", num(max(p["ratio"] for p in P["silt"][1:]), 2), "silt, silt mixtures and silty mud: highest low-frequency ratio")

    L.append("% plane-wave bottom loss (dB per reflection); fluid half-space unless stated")
    for a_, W in (("10", "Ten"), ("20", "Twenty"), ("30", "Thirty")):
        add(f"LossSandRun{W}", num(s["as_run"]["fluid_bottom_loss_db"][a_], 1), f"sand as run at {a_} degrees")
        add(f"LossSandTable{W}", num(s["kuperman_sand"]["fluid_bottom_loss_db"][a_], 1), f"sand, low-frequency table, at {a_} degrees")
        add(f"LossSandField{W}", num(s["zhou_sand"]["fluid_bottom_loss_db"][a_], 1), f"sand, field-derived ratio and attenuation, at {a_} degrees")
        add(f"LossGravelRun{W}", num(g["as_run"]["fluid_bottom_loss_db"][a_], 2), f"gravel as run at {a_} degrees")
        add(f"LossGravelTable{W}", num(g["kuperman_gravel"]["fluid_bottom_loss_db"][a_], 2), f"gravel, low-frequency table, at {a_} degrees")
        add(f"LossGravelShear{W}", num(res["gravel_as_run_with_shear"]["gravel"]["bottom_loss_db"][a_], 2),
            f"gravel as run with the tabulated gravel shear speed (elastic half-space) at {a_} degrees")
        add(f"LossGravelChalkShear{W}", num(res["gravel_as_run_with_shear"]["chalk"]["bottom_loss_db"][a_]),
            f"gravel as run with the chalk shear speed of 1000 m/s at {a_} degrees")
    lay = res["mud_layer_over_sand_silt_clay"]
    for a_, W in (("5", "Five"), ("10", "Ten")):
        add(f"LossClayRun{W}", num(lay["clay_half_space_as_run"][a_], 1), f"clay half-space as run at {a_} degrees")
        add(f"LossClayTable{W}", num(cl["kuperman_clay"]["fluid_bottom_loss_db"][a_], 1), f"clay half-space, low-frequency table, at {a_} degrees")
        add(f"LossMudLayer{W}", num(lay["by_thickness"]["3"][a_], 1), f"3 m of mud over sand-silt-clay at 15 Hz, {a_} degrees")
    add("LossClayMinFive", num(res["clay_half_space_min_loss_db"]["5"], 1), "least loss at 5 degrees over all clay and mud half-space sets")
    add("LossClayMinTen", num(res["clay_half_space_min_loss_db"]["10"], 1), "least loss at 10 degrees over all clay and mud half-space sets")
    lf_silt = [p_["fluid_bottom_loss_db"]["10"] for p_ in P["silt"][1:]]
    add("LossSiltRunTen", num(si["as_run"]["fluid_bottom_loss_db"]["10"], 1), "silt half-space as run at 10 degrees")
    add("LossSiltTableTen", num(si["kuperman_silt"]["fluid_bottom_loss_db"]["10"], 1), "silt half-space, low-frequency table, at 10 degrees")
    add("LossSiltLfTenLo", num(min(lf_silt), 1), "least loss at 10 degrees over the low-frequency silt and mixture sets")
    add("LossSiltLfTenHi", num(max(lf_silt), 1), "greatest loss at 10 degrees over those sets")
    add("CritSiltTable", num(si["kuperman_silt"]["critical_angle_deg"]), "silt, low-frequency table (ratio 1.05): critical angle (degrees)")
    add("MudLayerM", num(FULFORD["yellow_sea_mud_layer_m"]), "mud layer thickness reported as an upper value for the central Yellow Sea (m)")
    add("MudLayerWavelengths", num(lay["wavelength_in_mud_m"] / FULFORD["yellow_sea_mud_layer_m"]), "15 Hz wavelength in the mud over that thickness")
    add("MudSubstrateRatio", num(lay["substrate_ratio"], 3), "ratio of the sand-silt-clay under the mud layer")
    add("MudSubstrateCrit", num(lay["substrate_critical_angle_deg"]), "critical angle of that substrate (degrees)")

    L.append("% Pekeris cut-off at 15 Hz per site: cut-off depth (m) and first-mode cut-off at the median depth (Hz)")
    for key, K, cls in (("grand_banks", "Grb", "sand"), ("north_sea", "Nse", "sand"), ("yellow_sea", "Yse", "sand"), ("celtic_sea", "Cel", "sand")):
        R = C[key]["classes"][cls]["sets"]
        for pid, T in (("as_run", "Run"), ("kuperman_sand", "Table"), ("zhou_sand", "Field")):
            add(f"{K}CutDepth{T}", num(R[pid]["cutoff_depth_m_at_15hz"]), f"{C[key]['name']}, sand, {pid}: 15 Hz cut-off depth (m)")
            add(f"{K}Cut{T}", num(R[pid]["f1_hz_at_median_depth"], 1), "first-mode cut-off at the median depth (Hz)")
        add(f"{K}DepthMax", num(C[key]["depth_m"]["max"]), "greatest water depth (m)")
        add(f"{K}DepthMed", num(C[key]["depth_m"]["median"]), "median water depth (m)")
        add(f"{K}DepthMin", num(C[key]["depth_m"]["min"]), "least water depth (m)")
    for key, K in (("celtic_sea", "CelGravel"), ("nw_australia", "NwaGravel")):
        R = C[key]["classes"]["gravel"]["sets"]
        for pid, T in (("as_run", "Run"), ("kuperman_gravel", "Table")):
            add(f"{K}CutDepth{T}", num(R[pid]["cutoff_depth_m_at_15hz"]), f"{C[key]['name']}, gravel, {pid}: 15 Hz cut-off depth (m)")
            add(f"{K}Cut{T}", num(R[pid]["f1_hz_at_median_depth"], 1), "first-mode cut-off at the median depth (Hz)")
    R = C["persian_gulf"]["classes"]["silt"]["sets"]
    add("PguCutDepthTable", num(R["kuperman_silt"]["cutoff_depth_m_at_15hz"]), "Persian Gulf, silt ratio 1.05: 15 Hz cut-off depth (m)")
    add("PguDepthMax", num(C["persian_gulf"]["depth_m"]["max"]), "greatest water depth (m)")

    L.append(f"% first Pekeris mode at 15 Hz at the median depth: loss over {RANGE_KM:g} km (dB), order of magnitude")
    for key, K in (("grand_banks:sand", "Grb"), ("celtic_sea:sand", "CelSand"), ("yellow_sea:sand", "Yse")):
        R = M[key]["sets"]
        add(f"Mode{K}Run", num(R["as_run"]["loss_db_per_10km"]), f"{key}, as run")
        add(f"Mode{K}RunFieldAtten", num(R["as_run_with_zhou_attenuation"]["loss_db_per_10km"], 1), "ratio and density as run, field-derived attenuation at 50 Hz")
        if R["kuperman_sand"]:
            add(f"Mode{K}Table", num(R["kuperman_sand"]["loss_db_per_10km"]), "low-frequency table")
        if R["zhou_sand"]:
            add(f"Mode{K}Field", num(R["zhou_sand"]["loss_db_per_10km"], 1), "field-derived ratio and attenuation")
    for key, K in (("celtic_sea:gravel", "CelGravel"), ("nw_australia:gravel", "NwaGravel")):
        R = M[key]["sets"]
        add(f"Mode{K}Run", num(R["as_run"]["loss_db_per_10km"], 1), f"{key}, as run")
        add(f"Mode{K}Table", num(R["kuperman_gravel"]["loss_db_per_10km"], 1), "low-frequency table")
    add("ModeRangeKm", num(RANGE_KM), "range of the first-mode loss (km)")
    if SENS_JSON.exists():
        sensitivity_macros(json.loads(SENS_JSON.read_text()), add, L)
    MACROS.write_text("\n".join(L) + "\n")


SENS_SITES = {"grand_banks": "Grb", "yellow_sea": "Yse", "north_sea": "Nse", "celtic_sea": "Cel", "nw_australia": "Nwa", "persian_gulf": "Pgu"}
SENS_CASES = {"handbook": "Run", "shelf_table": "Table", "sand_field_ratio": "FieldRatio", "sand_field_both": "Field",
              "sand_field_atten": "FieldAtten", "gravel_table_ratio": "GravelRatio", "silt_mixture": "SiltMix",
              "clay_table": "ClayTable", "sand_field_atten_clay_table": "FieldAttenClayTable"}


def sensitivity_macros(sens: dict, add, L: list) -> None:
    """Macros of the propagation runs: detection range and shares of each transect per parameter set."""
    L.append("% ---- propagation runs of paper_sediment_sensitivity.py (output/paper_sediment_sensitivity.json) ----")
    L.append("% \\psdSens<Site><Set><Measure>. Site: Grb, Yse, Nse, Cel, Nwa, Pgu. Set: Run (handbook), Table (shelf table), FieldRatio (sand")
    L.append("% 1.061, handbook attenuation), Field (sand 1.061, field attenuation), FieldAtten (handbook sand ratio, field attenuation),")
    L.append("% GravelRatio (gravel 1.2), SiltMix, ClayTable, FieldAttenClayTable. Measure, at the vehicle start depth: Km (range at which")
    L.append("% the ratio first falls to 10 dB; the transect length where it never does), Cell (the same, or 'full'), DetPct, BandPct,")
    L.append("% LimitPct (share of the transect at or above 10 dB, between 10 and 30 dB, at or above 30 dB), CutPct (share deeper than the")
    L.append("% 15 Hz cut-off depth); for the best depth at each range: BestKm, BestCell, BestDetPct.")
    S = sens["sites"]
    length = max(v["transect_km"] for v in S.values())
    assert all(abs(v["transect_km"] - length) < 0.05 for v in S.values())
    add("SensTransectKm", num(length, 1), "length of the transects (km)")
    add("SensSeconds", num(sens["seconds"]), "computation time of all transects and sets (s)")
    add("SensRuns", str(sum(len(v["cases"]) for v in S.values())), "parabolic-equation computations")

    def km(m: dict) -> tuple[str, str]:
        e = m["detection_ends_km"]
        return (num(length, 1), "full") if e is None else (num(e, 1), num(e, 1))

    for site, K in SENS_SITES.items():
        for case, T in SENS_CASES.items():
            r = S[site]["cases"].get(case)
            if r is None:
                continue
            a, b = r["start_depth"], r["best_depth"]
            add(f"Sens{K}{T}Km", km(a)[0], f"{S[site]['name']}, {case}: range at which the ratio first falls to 10 dB, vehicle start depth (km)")
            add(f"Sens{K}{T}Cell", km(a)[1], "the same for a table; full: never within the transect")
            add(f"Sens{K}{T}DetPct", num(a["at_or_above_10db_pct"]), "share of the transect at or above 10 dB (%)")
            add(f"Sens{K}{T}BandPct", num(a["between_10_and_30db_pct"]), "share between 10 and 30 dB (%)")
            add(f"Sens{K}{T}LimitPct", num(a["at_or_above_30db_pct"]), "share at or above 30 dB (%)")
            add(f"Sens{K}{T}CutPct", num(r["transect_deeper_than_cutoff_pct"]), "share of the transect deeper than the 15 Hz cut-off depth (%)")
            add(f"Sens{K}{T}BestKm", km(b)[0], "range at which the ratio first falls to 10 dB at the best depth (km)")
            add(f"Sens{K}{T}BestCell", km(b)[1], "the same for a table")
            add(f"Sens{K}{T}BestDetPct", num(b["at_or_above_10db_pct"]), "share of the transect at or above 10 dB at the best depth (%)")

    def ends(site: str, depth: str = "start_depth") -> list:
        return [length if r[depth]["detection_ends_km"] is None else r[depth]["detection_ends_km"] for r in S[site]["cases"].values()]

    add("SensNseMaxKm", num(max(ends("north_sea")), 1), "North Sea: greatest detection range over all sets, vehicle start depth (km)")
    add("SensNseMaxBestKm", num(max(ends("north_sea", "best_depth")), 1), "the same at the best depth (km)")
    add("SensPguMaxKm", num(max(ends("persian_gulf")), 1), "Persian Gulf: greatest detection range over all sets, vehicle start depth (km)")
    add("SensPguMaxBestKm", num(max(ends("persian_gulf", "best_depth")), 1), "the same at the best depth (km)")
    edge = next(g_["to_km"] for g_ in S["yellow_sea"]["segments"] if g_["class"] == "sand")
    add("SensYseSandEdgeKm", num(edge, 1), "Yellow Sea transect: range of the sand-to-clay boundary (km)")
    add("SensYseBeyondSandKm", num(max(ends("yellow_sea")) - edge, 1), "Yellow Sea: greatest detection range beyond that boundary over all sets, vehicle start depth (km)")
    add("SensYseBeyondSandBestKm", num(max(ends("yellow_sea", "best_depth")) - edge, 1), "the same at the best depth (km)")
    # transects wholly shallower than the cut-off depth against transects deeper along 98 % or more (mixed ones left out)
    HB_ATTEN = ("handbook", "sand_field_ratio", "gravel_table_ratio")       # sets with the handbook attenuation in every class
    rows = [(case, r["transect_deeper_than_cutoff_pct"], length if r["start_depth"]["detection_ends_km"] is None else r["start_depth"]["detection_ends_km"])
            for v in S.values() for case, r in v["cases"].items()]
    shallow = [(c_, k_) for c_, pct, k_ in rows if pct == 0.0]
    deep = [(c_, k_) for c_, pct, k_ in rows if pct >= 98.0]
    add("SensShallowN", str(len(shallow)), "computations on a transect wholly shallower than the cut-off depth of the class under it")
    add("SensShallowMaxKm", num(max(k_ for _, k_ in shallow), 1), "greatest detection range among them, vehicle start depth (km)")
    add("SensDeepN", str(len(deep)), "computations on a transect deeper than the cut-off depth along 98 % or more")
    add("SensDeepMinKm", num(min(k_ for _, k_ in deep), 1), "least detection range among them (km)")
    add("SensShallowBookAttenMaxKm", num(max(k_ for c_, k_ in shallow if c_ in HB_ATTEN), 1), "the same greatest range among the sets with the handbook attenuation (km)")
    add("SensDeepBookAttenMinKm", num(min(k_ for c_, k_ in deep if c_ in HB_ATTEN), 1), "the same least range among the sets with the handbook attenuation (km)")
    # 21 Nov 2026 (review 5, item 1): the greatest range over exactly the sets shown in the table of the manuscript
    # (tab:sedsens: handbook, shelf table, field ratio, field, gravel), and the transects between the two groups above.
    SHOWN = ("handbook", "shelf_table", "sand_field_ratio", "sand_field_both", "gravel_table_ratio")

    def shown(site: str, depth: str) -> list:
        return [length if r[depth]["detection_ends_km"] is None else r[depth]["detection_ends_km"]
                for case, r in S[site]["cases"].items() if case in SHOWN]

    for site, K in (("north_sea", "Nse"), ("persian_gulf", "Pgu")):
        nm = "North Sea" if K == "Nse" else "Persian Gulf"
        add(f"Sens{K}ShownN", str(len(shown(site, "start_depth"))), f"{nm}: parameter sets shown in the table of the manuscript")
        add(f"Sens{K}ShownMaxKm", num(max(shown(site, "start_depth")), 1), f"{nm}: greatest detection range over the sets shown in the table, vehicle start depth (km)")
        add(f"Sens{K}ShownMaxBestKm", num(max(shown(site, "best_depth")), 1), "the same at the best depth (km)")
    add("SensDeepShareMinPct", "98", "least share of a transect deeper than the cut-off depth in the group of deeper transects (%)")
    mixed = [(c_, pct, k_) for c_, pct, k_ in rows if 0.0 < pct < 98.0 and c_ in HB_ATTEN]
    add("SensMixedBookAttenN", str(len(mixed)), "computations with the handbook attenuation on a transect deeper than the cut-off depth along part of the range (above 0, below 98 %)")
    add("SensMixedBookAttenMinKm", num(min(k_ for _, _, k_ in mixed), 1), "least detection range among them, vehicle start depth (km)")
    add("SensMixedBookAttenMaxKm", num(max(k_ for _, _, k_ in mixed), 1), "greatest detection range among them, vehicle start depth (km)")


def report(res: dict) -> None:
    print("as run against the handbook (ratio, density, loss parameter -> dB per wavelength):")
    for k, v in res["as_run_against_handbook"].items():
        print(f"  {k:7s} {v['handbook_row']:24s} ratio {v['ratio_handbook']:.4f}/{v['ratio_as_run']:.4f}  density {v['density_handbook']:.3f}/{v['density_as_run']:.3f}"
              f"  delta {v['loss_parameter_handbook']:.5f} -> {v['atten_from_handbook_db_per_wavelength']:.4f} against {v['atten_as_run_db_per_wavelength']:.3f}")
    print("\nparameter sets: ratio, density, attenuation (dB/wavelength), critical angle, fluid bottom loss at " + ", ".join(f"{a:g}" for a in ANGLES_DEG) + " deg")
    for cls, L in res["parameter_sets"].items():
        for p in L:
            ca = f"{p['critical_angle_deg']:5.1f}" if p["critical_angle_deg"] else "    -"
            bl = " ".join(f"{p['fluid_bottom_loss_db'][f'{a:g}']:6.2f}" for a in ANGLES_DEG)
            el = ("  elastic (cs %4.0f): " % p["shear_ms"] + " ".join(f"{p['elastic_bottom_loss_db'][f'{a:g}']:6.2f}" for a in ANGLES_DEG)) if "shear_ms" in p else ""
            print(f"  {cls:6s} {p['id']:24s} {p['ratio']:.4f} {p['density']:.3f} {p['atten']:.4f}  {ca}  {bl}{el}")
    print("\ngravel as run, shear speed 180 z^0.3 read at depth z (elastic half-space):")
    for z, v in res["gravel_as_run_shear_depth_sensitivity"].items():
        print(f"  z {z:>3s} m, {v['shear_ms']:5.0f} m/s: " + " ".join(f"{v['bottom_loss_db'][f'{a:g}']:6.2f}" for a in ANGLES_DEG))
    print("\ngravel as run with shear (elastic half-space):")
    for nm, v in res["gravel_as_run_with_shear"].items():
        print(f"  shear of {nm:8s} {v['shear_ms']:5.0f} m/s: " + " ".join(f"{v['bottom_loss_db'][f'{a:g}']:6.2f}" for a in ANGLES_DEG))
    lay = res["mud_layer_over_sand_silt_clay"]
    print("\nmud layer over sand-silt-clay at 15 Hz:")
    for d, v in lay["by_thickness"].items():
        print(f"  {d} m: " + " ".join(f"{v[f'{a:g}']:6.2f}" for a in ANGLES_DEG))
    print("\nPekeris cut-off (15 Hz cut-off depth, f1 at the median depth, side):")
    for key, s in res["cutoff"].items():
        for cls, v in s["classes"].items():
            for pid, r in v["sets"].items():
                if r["trapped"]:
                    print(f"  {s['name']:20s} {cls:6s} {pid:24s} ratio {r['ratio']:.4f}  h15 {r['cutoff_depth_m_at_15hz']:6.1f} m  f1 {r['f1_hz_at_median_depth']:6.2f} Hz  {r['side_at_15hz']}"
                          f"   (depth {s['depth_m']['min']:.0f}-{s['depth_m']['max']:.0f}, median {s['depth_m']['median']:.0f})")
                else:
                    print(f"  {s['name']:20s} {cls:6s} {pid:24s} ratio {r['ratio']:.4f}  {r['side_at_15hz']}")
    print(f"\nfirst-mode loss over {RANGE_KM:g} km at the median depth (dB; first-order estimate in brackets):")
    for key, v in res["first_mode_loss"].items():
        for pid, r in v["sets"].items():
            print(f"  {key:20s} {pid:34s} " + (f"{r['loss_db_per_10km']:8.2f} ({r['first_order_db_per_10km']:.2f})  mode angle {r['grazing_angle_deg']:.1f} deg, f1 {r['f1_hz']:.1f} Hz" if r else "below the cut-off"))
    print()
    for k, v in res["claims"].items():
        print(("  ok   " if v else "  FAIL ") + k)


if __name__ == "__main__":
    raise SystemExit(main())
