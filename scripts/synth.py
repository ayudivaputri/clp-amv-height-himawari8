# Stage 2: synthetic thin-cirrus-over-lower-cloud composites (numpy only, used by s08 and s09).
# A real lower scene (no ice cloud) is covered by a cirrus layer whose texture comes from a real cold-cloud patch
# of another place/time. Simple plane-parallel physics, randomised per sample (domain randomisation):
#   IR (B11, B13, B14, B15): I = (1 - eps_b) * B_b(T_below) + eps_b * B_b(T_ci),  eps_b = 1 - exp(-k_b * tau13)
#       k13 = 1, k15 = beta in [1.05, 1.35] (ice absorbs more at 12.4 um: positive B13-B15 split-window difference),
#       k14 = 1 + 0.5 (beta - 1), k11 in [0.80, 1.00]; scattering in the IR is neglected
#   VIS (B03): adding of a non-absorbing cirrus layer, R = Rc + (1 - Rc)^2 Rb / (1 - Rc Rb),
#       Rc = (1 - g) tau_v / (2 + (1 - g) tau_v), tau_v = r_v * tau13, r_v in [1.8, 2.4], g in [0.70, 0.80]
#   tau13 = tau_max * s^gamma, s in [0, 1] = coldness of the source patch, (260 K - B13) / (260 K - 210 K)
# CNN targets (known by construction): eps13 (upper layer), B13 below (K), B03 below (reflectance).
import numpy as np

BANDS = ("albedo_03", "tbb_11", "tbb_13", "tbb_14", "tbb_15")
I03, I11, I13, I14, I15 = range(5)
WAVENUM = {I11: 1163.8, I13: 961.1, I14: 891.4, I15: 810.0}       # AHI central wavenumbers, cm-1 (approx.)
C1, C2 = 1.191042e-5, 1.4387752


def planck(nu, t):
    return C1 * nu ** 3 / np.expm1(C2 * nu / t)


def inv_planck(nu, rad):
    return C2 * nu / np.log1p(C1 * nu ** 3 / np.maximum(rad, 1e-12))


def sample_params(rng, p_clear=0.15):
    beta = rng.uniform(1.05, 1.35)
    return dict(tau_max=0.0 if rng.random() < p_clear else float(np.exp(rng.uniform(np.log(0.3), np.log(4.0)))),
                gamma=rng.uniform(0.7, 1.5), t_ci=rng.uniform(200.0, 240.0), t_var=rng.uniform(0.0, 0.4),
                k={I11: rng.uniform(0.80, 1.00), I13: 1.0, I14: 1.0 + 0.5 * (beta - 1.0), I15: beta},
                r_v=rng.uniform(1.8, 2.4), g=rng.uniform(0.70, 0.80))


def coldness(b13_src):
    return np.clip((260.0 - b13_src) / 50.0, 0.0, 1.0)


def composite(low, src_b13, p):
    """low: (5, H, W) real lower scene; src_b13: (H, W) B13 of the cirrus-source patch.
    Returns comp (5, H, W) and target (3, H, W) = eps13, B13 below, B03 below (float32)."""
    s = coldness(src_b13)
    tau = p["tau_max"] * s ** p["gamma"]
    tci = p["t_ci"] + p["t_var"] * (np.clip(src_b13, 190.0, 260.0) - np.mean(np.clip(src_b13, 190.0, 260.0)))
    tci = np.clip(tci, 190.0, 250.0)
    comp = np.empty_like(low, dtype=np.float32)
    for b, nu in WAVENUM.items():
        eps = 1.0 - np.exp(-p["k"][b] * tau)
        rad = (1.0 - eps) * planck(nu, low[b].astype(np.float64)) + eps * planck(nu, tci)
        comp[b] = inv_planck(nu, rad)
    tv = (1.0 - p["g"]) * p["r_v"] * tau
    rc = tv / (2.0 + tv)
    rb = np.clip(low[I03], 0.0, 1.2)
    comp[I03] = rc + (1.0 - rc) ** 2 * rb / (1.0 - rc * np.minimum(rb, 0.99))
    target = np.stack([1.0 - np.exp(-tau), low[I13], low[I03]]).astype(np.float32)
    return comp, target


def net_input(x):
    """(5, H, W) observed bands -> (7, H, W) normalised CNN input (bands + split-window differences)."""
    return np.stack([x[I03],
                     (x[I11] - 260.0) / 40.0, (x[I13] - 260.0) / 40.0, (x[I14] - 260.0) / 40.0,
                     (x[I15] - 260.0) / 40.0,
                     (x[I13] - x[I15]) / 5.0, (x[I11] - x[I13]) / 5.0]).astype(np.float32)


def net_target(t):
    """eps13, B13 below, B03 below -> normalised (same scales as the input)."""
    return np.stack([t[0], (t[1] - 260.0) / 40.0, t[2]]).astype(np.float32)


def denorm_target(y):
    return np.stack([y[0], y[1] * 40.0 + 260.0, y[2]])
