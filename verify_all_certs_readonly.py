"""
Read-Only Standalone Verifier for All 27 Archived Exact-Q Spherical-Cap Beamforming Certificates.
- Imports ZERO certificate-generation code (read-only over certs_exact_q/*.json).
- Sets mp.mp.dps = 80 and mp.iv.dps = 80 throughout; converts mpmath.iv interval endpoints
  to exact Python Fractions via exact binary mantissas (ZERO nearest-rounding loss!).
- Uses explicit RuntimeError guards (safe under `python -O`).
- Verifies for every certificate:
    1. Exact cap cosine containment c0 <= cos(theta0) in 80-digit mpmath.iv.
    2. Exact 80-digit outward-rounded modal enclosures |b_true_l - b_cert_l| <= b_err_l and eps_L >= eps_L_analytic.
    3. Exact polynomial identity M - SOS === 0 in Q[xi] (1D) or Q[tx, xi] (2D).
    4. Exact arbitrary-precision rational LDL^T strict positive definiteness (D_i > 0).
    5. Exact rational ceiling formula DF_UB = q_norm2 / (1 - s_ub * R_tot)^2 with s_ub^2 >= N/gamma0.
    6. 2,000 feasible random physical arrays per certificate (54,000/54,000 total; 0 violations).
"""
import os, glob, json, math
from fractions import Fraction
import numpy as np
import mpmath as mp
from validated_bessel_iv import validated_modal_enclosures_iv, iv_endpoints_exact_frac

mp.mp.dps = 80
mp.iv.dps = 80

def require(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")

def _no_dup_pairs(pairs):
    d = {}
    for k, v in pairs:
        require(k not in d, f"Duplicate JSON key: {k!r}")
        d[k] = v
    return d

def json_load_strict(path):
    with open(path, "r") as f:
        return json.load(f, object_pairs_hook=_no_dup_pairs)

EXPECTED_CERT_MANIFEST = {
    "end_open_30_ka1_N2_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 30, 90, Fraction(1, 1), 2, Fraction(1, 1), Fraction(108253175473, 125000000000), 8),
    "end_open_30_ka1_N4_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 30, 90, Fraction(1, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 8),
    "end_open_30_ka2_N4_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 30, 90, Fraction(2, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 8),
    "end_open_60_ka1_N4_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 60, 90, Fraction(1, 1), 4, Fraction(1, 1), Fraction(1, 2), 8),
    "end_open_60_ka2_N8_g2.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 60, 90, Fraction(2, 1), 8, Fraction(2, 1), Fraction(1, 2), 8),
    "end_rigid_30_ka1_N2_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "rigid", 30, 90, Fraction(1, 1), 2, Fraction(1, 1), Fraction(108253175473, 125000000000), 8),
    "end_rigid_30_ka1_N4_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "rigid", 30, 90, Fraction(1, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 8),
    "end_rigid_60_ka2_N8_g2.json": ("endfire_2d_matrix_putinar_tx_xi", "rigid", 60, 90, Fraction(2, 1), 8, Fraction(2, 1), Fraction(1, 2), 8),
    "full_open_180_ka1_k2.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(1, 1), 2, Fraction(1, 1), Fraction(-1, 1), 10),
    "full_open_180_ka1_k4.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(1, 1), 4, Fraction(1, 1), Fraction(-1, 1), 10),
    "full_open_180_ka2_k4.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(2, 1), 4, Fraction(1, 1), Fraction(-1, 1), 12),
    "full_rigid_180_ka1_k2.json": ("onaxis_1d_matrix_lukacs", "rigid", 180, 0, Fraction(1, 1), 2, Fraction(1, 1), Fraction(-1, 1), 10),
    "full_rigid_180_ka1_k4.json": ("onaxis_1d_matrix_lukacs", "rigid", 180, 0, Fraction(1, 1), 4, Fraction(1, 1), Fraction(-1, 1), 10),
    "full_rigid_180_ka2_k4.json": ("onaxis_1d_matrix_lukacs", "rigid", 180, 0, Fraction(2, 1), 4, Fraction(1, 1), Fraction(-1, 1), 12),
    "lean_end_open_30_ka1_N2_g1.json": ("endfire_2d_matrix_putinar_tx_xi", "open", 30, 90, Fraction(1, 1), 2, Fraction(1, 1), Fraction(433, 500), 8),
    "open_180_ka1_N18_g4.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(1, 1), 18, Fraction(4, 1), Fraction(-1, 1), 10),
    "open_180_ka2_N18_g4.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(2, 1), 18, Fraction(4, 1), Fraction(-1, 1), 12),
    "open_180_ka4_N18_g4.json": ("onaxis_1d_matrix_lukacs", "open", 180, 0, Fraction(4, 1), 18, Fraction(4, 1), Fraction(-1, 1), 16),
    "open_30_ka1_N2_g1.json": ("onaxis_1d_matrix_lukacs", "open", 30, 0, Fraction(1, 1), 2, Fraction(1, 1), Fraction(108253175473, 125000000000), 10),
    "open_30_ka1_N4_g1.json": ("onaxis_1d_matrix_lukacs", "open", 30, 0, Fraction(1, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 10),
    "open_30_ka2_N4_g1.json": ("onaxis_1d_matrix_lukacs", "open", 30, 0, Fraction(2, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 12),
    "open_60_ka1_N4_g1.json": ("onaxis_1d_matrix_lukacs", "open", 60, 0, Fraction(1, 1), 4, Fraction(1, 1), Fraction(1, 2), 10),
    "open_60_ka2_N8_g2.json": ("onaxis_1d_matrix_lukacs", "open", 60, 0, Fraction(2, 1), 8, Fraction(2, 1), Fraction(1, 2), 12),
    "open_90_ka2_N8_g2.json": ("onaxis_1d_matrix_lukacs", "open", 90, 0, Fraction(2, 1), 8, Fraction(2, 1), Fraction(0, 1), 12),
    "rigid_180_ka2_N18_g4.json": ("onaxis_1d_matrix_lukacs", "rigid", 180, 0, Fraction(2, 1), 18, Fraction(4, 1), Fraction(-1, 1), 12),
    "rigid_30_ka1_N4_g1.json": ("onaxis_1d_matrix_lukacs", "rigid", 30, 0, Fraction(1, 1), 4, Fraction(1, 1), Fraction(108253175473, 125000000000), 10),
    "rigid_60_ka2_N8_g2.json": ("onaxis_1d_matrix_lukacs", "rigid", 60, 0, Fraction(2, 1), 8, Fraction(2, 1), Fraction(1, 2), 12),
}

def frac(p, label="rational"):
    require(
        isinstance(p, list) and len(p) == 2
        and type(p[0]) is int and type(p[1]) is int
        and p[1] > 0,
        f"{label}: expected strict [int, pos_int] rational pair, got {p!r}",
    )
    return Fraction(p[0], p[1])

def strict_int(v, label):
    require(type(v) is int, f"{label}: expected exact int, got {v!r}")
    return v

def strict_finite_float(v, label):
    require(isinstance(v, (int, float)) and type(v) is not bool and math.isfinite(v),
            f"{label}: expected finite number, got {v!r}")
    return float(v)

def poly1_mul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == 0: continue
        for j, y in enumerate(b):
            if y == 0: continue
            out[i + j] += x * y
    return out

def poly1_sub(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)]

def legendre_q(L):
    P = [[Fraction(1)]]
    if L >= 1: P.append([Fraction(0), Fraction(1)])
    for l in range(1, L):
        a = Fraction(2 * l + 1, l + 1)
        b = Fraction(l, l + 1)
        nxt = [Fraction(0)] * (l + 2)
        for k, v in enumerate(P[-1]): nxt[k + 1] += a * v
        for k, v in enumerate(P[-2]): nxt[k] -= b * v
        P.append(nxt)
    return P

def cheb_q(deg):
    T = [[Fraction(1)]]
    if deg >= 1: T.append([Fraction(0), Fraction(1)])
    for k in range(1, deg):
        nxt = [Fraction(0)] * (k + 2)
        for j, v in enumerate(T[-1]): nxt[j + 1] += 2 * v
        for j, v in enumerate(T[-2]): nxt[j] -= v
        T.append(nxt)
    return T

def compose_lin_1d_q(p, mid, half):
    out = [Fraction(0)]
    lin = [mid, half]
    pw = [Fraction(1)]
    for coeff in p:
        if coeff != 0:
            if len(out) < len(pw): out += [Fraction(0)] * (len(pw) - len(out))
            for k, v in enumerate(pw): out[k] += coeff * v
        pw = poly1_mul(pw, lin)
    return out

def mul2_q(A, B):
    out = {}
    for (a1, c1), v1 in A.items():
        if v1 == 0: continue
        for (a2, c2), v2 in B.items():
            if v2 == 0: continue
            k = (a1 + a2, c1 + c2)
            out[k] = out.get(k, Fraction(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}

def add2_q(A, B, sc=Fraction(1)):
    out = dict(A)
    for k, v in B.items():
        out[k] = out.get(k, Fraction(0)) + sc * v
    return {k: v for k, v in out.items() if v != 0}

def sub_z_to_xi_2d_q(poly_xz, mid, half, max_deg):
    z_lin = {(0, 0): mid, (0, 1): half}
    zp = [{(0, 0): Fraction(1)}]
    for _ in range(max_deg):
        zp.append(mul2_q(zp[-1], z_lin))
    out = {}
    for (a, c), v in poly_xz.items():
        if v == 0: continue
        out = add2_q(out, mul2_q({(a, 0): v}, zp[c]))
    return out

def even_y_harmonics_q(L):
    P = legendre_q(L)
    def deriv(p): return [p[k] * k for k in range(1, len(p))] if len(p) > 1 else [Fraction(0)]
    y2 = {(0, 0): Fraction(1), (2, 0): Fraction(-1), (0, 2): Fraction(-1)}
    lm_list, U_list, nu_list = [], [], []
    for l in range(L + 1):
        Pm = list(P[l])
        for m in range(l + 1):
            if m > 0: Pm = deriv(Pm)
            Pm_2d = {(0, k): v for k, v in enumerate(Pm) if v != 0}
            re_poly = {}
            for j in range(m // 2 + 1):
                k = 2 * j
                coeff = Fraction((-1) ** j * math.comb(m, k))
                term = {(m - k, 0): coeff}
                for _ in range(j):
                    term = mul2_q(term, y2)
                re_poly = add2_q(re_poly, term)
            U = mul2_q(Pm_2d, re_poly)
            base = Fraction(math.factorial(l + m), math.factorial(l - m) * (2 * l + 1))
            nu = base if m == 0 else base / 2
            lm_list.append((l, m))
            U_list.append(U)
            nu_list.append(nu)
    return lm_list, U_list, nu_list

def exact_ldlt_strict_pd(G_raw, expected_n=None, label="G"):
    require(isinstance(G_raw, list) and len(G_raw) > 0, f"{label}: empty or non-list Gram matrix")
    n = len(G_raw)
    if expected_n is not None:
        require(n == expected_n, f"{label}: expected {expected_n}x{expected_n}, got {n} rows")
    for i, row in enumerate(G_raw):
        require(isinstance(row, list) and len(row) == n, f"{label}: row {i} has bad length")
    G = [[frac(G_raw[i][j], f"{label}[{i}][{j}]") for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            require(G[i][j] == G[j][i], f"Asymmetric Gram entry ({i},{j})")
    L_mat = [[Fraction(0)] * n for _ in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        s = G[j][j] - sum(L_mat[j][k] * L_mat[j][k] * D[k] for k in range(j))
        require(s > 0, f"Non-positive LDL^T pivot at j={j}: {float(s):.3e}")
        D[j] = s
        L_mat[j][j] = Fraction(1)
        for i in range(j + 1, n):
            L_mat[i][j] = (G[i][j] - sum(L_mat[i][k] * L_mat[j][k] * D[k] for k in range(j))) / s
    return min(float(d) for d in D)

def verify_mc_arrays(cert, df_ub_flt, n_trials=2000):
    N = cert["N"]
    th0 = math.radians(cert["theta0_deg"])
    psi = math.radians(cert["psi_deg"])
    ka = float(frac(cert["ka"]))
    gamma0 = float(frac(cert["gamma0"]))
    mode = cert["mode"]
    L_mc = max(cert["L"] + 8, 22)
    u0 = np.array([math.sin(psi), 0.0, math.cos(psi)])

    bR_mc, bI_mc, _, _ = validated_modal_enclosures_iv(L_mc, frac(cert["ka"]), mode=mode)
    b_mc = np.array([complex(float(bR_mc[l]), float(bI_mc[l])) for l in range(L_mc + 1)])
    ell = np.arange(L_mc + 1)
    w_l = (2 * ell + 1) * (1j ** ell) * b_mc
    w_g = (2 * ell + 1) * (np.abs(b_mc) ** 2)

    rng = np.random.default_rng(12345 + N * 31 + cert["theta0_deg"] * 7 + cert["psi_deg"])
    c0_f = math.cos(th0)
    feasible = 0
    max_df = 0.0
    for _ in range(n_trials):
        zs = rng.uniform(c0_f, 1.0, N)
        phis = rng.uniform(0.0, 2.0 * math.pi, N)
        rs = np.sqrt(np.maximum(0.0, 1.0 - zs * zs))
        pts = np.column_stack([rs * np.cos(phis), rs * np.sin(phis), zs])
        dots_u = np.clip(pts @ u0, -1.0, 1.0)
        P_u = np.polynomial.legendre.legvander(dots_u, L_mc)
        d_vec = P_u @ w_l
        dots_ij = np.clip(pts @ pts.T, -1.0, 1.0)
        P_ij = np.polynomial.legendre.legvander(dots_ij.ravel(), L_mc)
        G_mat = (P_ij @ w_g).reshape(N, N)
        G_mat = 0.5 * (G_mat + G_mat.T)
        # Solve WNG-constrained MVDR via bisection on diagonal loading
        def w_mu(mu):
            v = np.linalg.solve(G_mat + mu * np.eye(N), d_vec)
            return v / np.vdot(v, d_vec)
        w0 = w_mu(1e-10)
        if 1.0 / np.real(np.vdot(w0, w0)) >= gamma0:
            w = w0
        else:
            lo, hi = 0.0, 1.0
            while 1.0 / np.real(np.vdot(w_mu(hi), w_mu(hi))) < gamma0 and hi < 1e10:
                hi *= 2.0
            if 1.0 / np.real(np.vdot(w_mu(hi), w_mu(hi))) < gamma0:
                continue
            for _it in range(45):
                m = 0.5 * (lo + hi)
                if 1.0 / np.real(np.vdot(w_mu(m), w_mu(m))) >= gamma0:
                    hi = m
                else:
                    lo = m
            w = w_mu(hi)
        wng = 1.0 / float(np.real(np.vdot(w, w)))
        if wng < gamma0 * (1.0 - 1e-7):
            continue
        df = 1.0 / float(np.real(np.vdot(w, G_mat @ w)))
        feasible += 1
        if df > max_df: max_df = df
        require(df <= df_ub_flt * (1.0 + 1e-7), f"MC violation! df={df} > ub={df_ub_flt}")
    require(feasible == n_trials, f"Only {feasible}/{n_trials} feasible MC draws")
    return feasible, max_df

EXPECTED_KEYS_1D = {
    "G0", "G1", "L", "N", "R_tot", "b_I", "b_R", "b_err", "c0", "c_I", "c_R",
    "delta_coeff", "df_cert", "di_cert_db", "eps_L", "gamma0", "ka",
    "min_D0", "min_D1", "mode", "psi_deg", "q_norm2", "r_sos", "runtime_s",
    "s_ub", "theta0_deg", "type",
}
EXPECTED_KEYS_2D = {
    "G_blocks", "L", "N", "R_tot", "b_I", "b_R", "b_err", "c0", "c_I", "c_R",
    "delta_coeff", "df_cert", "di_cert_db", "eps_L", "gamma0", "ka",
    "min_Ds", "mode", "psi_deg", "q_norm2", "r_sos", "runtime_s",
    "s_ub", "sx", "theta0_deg", "type",
}

def verify_cert_readonly(path, run_mc=True, expected_regime=None):
    cert = json_load_strict(path)
    bn = os.path.basename(path)
    nm = os.path.splitext(bn)[0]
    require(isinstance(cert, dict), f"{nm}: certificate root must be JSON object")
    ctype = cert.get("type")
    if ctype == "onaxis_1d_matrix_lukacs":
        require(set(cert.keys()) == EXPECTED_KEYS_1D, f"{nm}: unexpected/missing 1D schema keys")
    elif ctype == "endfire_2d_matrix_putinar_tx_xi":
        require(set(cert.keys()) == EXPECTED_KEYS_2D, f"{nm}: unexpected/missing 2D schema keys")
    else:
        raise RuntimeError(f"VERIFICATION FAILED: {nm}: unknown cert type {ctype!r}")

    L = strict_int(cert["L"], f"{nm}.L")
    N = strict_int(cert["N"], f"{nm}.N")
    mode = cert["mode"]
    require(mode in ("open", "rigid"), f"{nm}: invalid mode {mode!r}")
    require(L >= 2 and L % 2 == 0, f"{nm}: L must be even integer >= 2, got {L}")
    require(N >= 1, f"{nm}: N must be >= 1, got {N}")
    ka = frac(cert["ka"], f"{nm}.ka")
    c0 = frac(cert["c0"], f"{nm}.c0")
    gamma0 = frac(cert["gamma0"], f"{nm}.gamma0")
    th0_deg = strict_int(cert["theta0_deg"], f"{nm}.theta0_deg")
    psi_deg = strict_int(cert["psi_deg"], f"{nm}.psi_deg")
    require(0 < th0_deg <= 180, f"{nm}: theta0_deg out of (0,180]: {th0_deg}")
    require(psi_deg in (0, 90), f"{nm}: psi_deg must be 0 or 90, got {psi_deg}")
    require(ka > 0, f"{nm}: ka must be > 0, got {ka}")
    require(gamma0 > 0 and gamma0 <= Fraction(N), f"{nm}: gamma0 out of (0, N]: {gamma0}")
    require(Fraction(-1) <= c0 < Fraction(1), f"{nm}: c0 out of [-1, 1): {c0}")
    rt_s = strict_finite_float(cert["runtime_s"], f"{nm}.runtime_s")
    require(rt_s >= 0.0, f"{nm}: negative runtime_s={rt_s}")
    actual_regime = (ctype, mode, th0_deg, psi_deg, ka, N, gamma0, c0, L)
    if expected_regime is not None:
        require(actual_regime == expected_regime, f"{nm}: regime mismatch {actual_regime} != expected {expected_regime}")
    elif bn in EXPECTED_CERT_MANIFEST:
        require(actual_regime == EXPECTED_CERT_MANIFEST[bn], f"{nm}: filename-to-regime manifest mismatch {actual_regime} != {EXPECTED_CERT_MANIFEST[bn]}")

    # 1. Exact 80-digit outward cap cosine check using exact binary-mantissa Fraction endpoints
    mp.mp.dps = 80
    mp.iv.dps = 80
    if th0_deg == 180:
        require(c0 == Fraction(-1), f"{nm}: expected c0=-1 for 180 deg")
    elif th0_deg == 90:
        require(c0 <= Fraction(0), f"{nm}: expected c0<=0 for 90 deg")
    elif th0_deg == 60:
        require(c0 <= Fraction(1, 2), f"{nm}: expected c0<=1/2 for 60 deg")
    elif th0_deg == 30:
        cos_lo, _ = iv_endpoints_exact_frac(mp.iv.cos(mp.iv.pi / 6))
        require(c0 > 0 and 4 * c0 * c0 <= 3 and c0 <= cos_lo, f"{nm}: c0 > sqrt(3)/2")
    else:
        cos_lo, _ = iv_endpoints_exact_frac(mp.iv.cos(mp.iv.mpf(th0_deg) * mp.iv.pi / 180))
        require(c0 <= cos_lo, f"{nm}: c0={c0} > cos_lo({th0_deg} deg)")

    # 2. Exact 80-digit outward modal enclosure check (ZERO nearest rounding!)
    require(ka < 2 * L + 3, f"{nm}: ka >= 2L+3")
    bR_iv, bI_iv, bErr_iv, epsL_iv = validated_modal_enclosures_iv(L, ka, mode=mode)
    require(isinstance(cert["b_R"], list) and isinstance(cert["b_I"], list) and isinstance(cert["b_err"], list), f"{nm}: modal lists required")
    bR = [frac(p, f"{nm}.b_R[{i}]") for i, p in enumerate(cert["b_R"])]
    bI = [frac(p, f"{nm}.b_I[{i}]") for i, p in enumerate(cert["b_I"])]
    bErr = [frac(p, f"{nm}.b_err[{i}]") for i, p in enumerate(cert["b_err"])]
    epsL = frac(cert["eps_L"], f"{nm}.eps_L")
    require(len(bR) == L + 1 and len(bI) == L + 1 and len(bErr) == L + 1, f"{nm}: modal len")
    require(all(e >= 0 for e in bErr), f"{nm}: negative b_err")
    if mode == "open":
        require(all(v == 0 for v in bI), f"{nm}: nonzero b_I in open mode")
    for l in range(L + 1):
        require(bErr_iv[l] + abs(bR_iv[l] - bR[l]) + abs(bI_iv[l] - bI[l]) <= bErr[l],
                f"{nm}: modal enclosure failed at l={l}")
    require(epsL >= 0 and epsL >= epsL_iv, f"{nm}: eps_L too small")

    require(isinstance(cert["c_R"], list) and isinstance(cert["c_I"], list), f"{nm}: c_R/c_I lists required")
    cR = [frac(p, f"{nm}.c_R[{i}]") for i, p in enumerate(cert["c_R"])]
    cI = [frac(p, f"{nm}.c_I[{i}]") for i, p in enumerate(cert["c_I"])]
    r_sos = frac(cert["r_sos"], f"{nm}.r_sos")
    require(r_sos > 0, f"{nm}: r_sos must be > 0")
    s_ub = frac(cert["s_ub"], f"{nm}.s_ub")
    require(s_ub > 0 and s_ub * s_ub >= Fraction(N) / gamma0, f"{nm}: s_ub^2 < N/gamma0")

    mid = (Fraction(1) + c0) / 2
    half = (Fraction(1) - c0) / 2

    if cert["type"] == "onaxis_1d_matrix_lukacs":
        require(psi_deg == 0, f"{nm}: 1D cert requires psi_deg==0")
        require(len(cR) == L + 1 and len(cI) == L + 1, f"{nm}: 1D c_R/c_I length mismatch (expected {L+1})")
        P = legendre_q(L)
        eR_z = [Fraction(0)] * (L + 1)
        eI_z = [Fraction(0)] * (L + 1)
        for l in range(L + 1):
            rem = l % 4
            wr, wi = [(bR[l], bI[l]), (-bI[l], bR[l]), (-bR[l], -bI[l]), (bI[l], -bR[l])][rem]
            wr *= (2 * l + 1); wi *= (2 * l + 1)
            dr, di = Fraction(1) - cR[l], -cI[l]
            ar, ai = wr * dr - wi * di, wr * di + wi * dr
            for k, v in enumerate(P[l]):
                eR_z[k] += ar * v; eI_z[k] += ai * v
        eR_xi = compose_lin_1d_q(eR_z, mid, half)
        eI_xi = compose_lin_1d_q(eI_z, mid, half)

        # Reconstruct SOS polynomial matrix in Q[xi] and check EXACT ZERO residual
        d0, d1 = L // 2, L // 2 - 1
        T0, T1 = cheb_q(d0), cheb_q(d1)
        m0, m1 = d0 + 1, d1 + 1
        minD0_calc = exact_ldlt_strict_pd(cert["G0"], expected_n=3 * m0, label=f"{nm}.G0")
        minD1_calc = exact_ldlt_strict_pd(cert["G1"], expected_n=3 * m1, label=f"{nm}.G1")
        minD0_decl = strict_finite_float(cert["min_D0"], f"{nm}.min_D0")
        minD1_decl = strict_finite_float(cert["min_D1"], f"{nm}.min_D1")
        require(minD0_decl > 0 and abs(minD0_decl - minD0_calc) <= 1e-9 * max(1.0, abs(minD0_calc)), f"{nm}: min_D0 mismatch")
        require(minD1_decl > 0 and abs(minD1_decl - minD1_calc) <= 1e-9 * max(1.0, abs(minD1_calc)), f"{nm}: min_D1 mismatch")
        G0 = [[frac(x, f"{nm}.G0") for x in row] for row in cert["G0"]]
        G1 = [[frac(x, f"{nm}.G1") for x in row] for row in cert["G1"]]
        minD = min(minD0_calc, minD1_calc)

        def eval_block_1d(G, T, m, p, q):
            acc = [Fraction(0)]
            for i in range(m):
                for j in range(m):
                    g = G[p * m + i][q * m + j]
                    if g == 0: continue
                    prod = poly1_mul(T[i], T[j])
                    if len(acc) < len(prod): acc += [Fraction(0)] * (len(prod) - len(acc))
                    for k, v in enumerate(prod): acc[k] += g * v
            return acc

        w1 = [Fraction(1), Fraction(0), Fraction(-1)]
        tgts = {(0,0): [r_sos], (1,1): [r_sos], (2,2): [r_sos], (0,1): eR_xi, (0,2): eI_xi, (1,2): []}
        for (p, q), tgt in tgts.items():
            s0 = eval_block_1d(G0, T0, m0, p, q)
            s1 = poly1_mul(w1, eval_block_1d(G1, T1, m1, p, q))
            n_max = max(len(s0), len(s1))
            sos = [(s0[k] if k < len(s0) else Fraction(0)) + (s1[k] if k < len(s1) else Fraction(0)) for k in range(n_max)]
            diff = poly1_sub(tgt, sos)
            require(all(v == 0 for v in diff), f"{nm}: nonzero 1D polynomial residual at block ({p},{q})")

        d_coeff = sum((2 * l + 1) * (abs(Fraction(1) - cR[l]) + abs(cI[l])) * bErr[l] for l in range(L + 1))
        q_norm2 = sum((2 * l + 1) * (cR[l] ** 2 + cI[l] ** 2) for l in range(L + 1))

    elif cert["type"] == "endfire_2d_matrix_putinar_tx_xi":
        require(psi_deg == 90, f"{nm}: 2D cert requires psi_deg==90")
        require(L >= 4, f"{nm}: 2D cert requires L >= 4")
        sx = frac(cert["sx"], f"{nm}.sx")
        require(sx > 0, f"{nm}: sx must be positive")
        lm_list, U_xz, nu_list = even_y_harmonics_q(L)
        require(len(cR) == len(lm_list) and len(cI) == len(lm_list),
                f"{nm}: 2D c_R/c_I length mismatch (expected {len(lm_list)}, got {len(cR)}/{len(cI)})")
        U_u0 = [sum(v * (Fraction(1) ** a) * (Fraction(0) ** c) for (a, c), v in U.items()) for U in U_xz]
        def to_tx_xi(poly_xz):
            pxi = sub_z_to_xi_2d_q(poly_xz, mid, half, L)
            return {(a, c): v * (sx ** a) for (a, c), v in pxi.items() if v != 0}
        U_tx = [to_tx_xi(U) for U in U_xz]
        eR_2d, eI_2d = {}, {}
        for idx, (l, m) in enumerate(lm_list):
            rem = l % 4
            br, bi = [(bR[l], bI[l]), (-bI[l], bR[l]), (-bR[l], -bI[l]), (bI[l], -bR[l])][rem]
            dr, di = U_u0[idx] - cR[idx], -cI[idx]
            inv_nu = Fraction(1) / nu_list[idx]
            eR_2d = add2_q(eR_2d, U_tx[idx], (br * dr - bi * di) * inv_nu)
            eI_2d = add2_q(eI_2d, U_tx[idx], (br * di + bi * dr) * inv_nu)

        W1 = to_tx_xi({(0, 0): Fraction(1), (2, 0): Fraction(-1), (0, 2): Fraction(-1)})
        W2 = {(0, 0): Fraction(1), (0, 1): Fraction(1)}
        W_list = [{(0, 0): Fraction(1)}, W1, W2, mul2_q(W2, W1)]
        degs = [L // 2, (L - 2) // 2, (L - 1) // 2, (L - 3) // 2]
        require(isinstance(cert["G_blocks"], list) and len(cert["G_blocks"]) == 4, f"{nm}: expected 4 G_blocks")
        require(isinstance(cert["min_Ds"], list) and len(cert["min_Ds"]) == 4, f"{nm}: expected 4 min_Ds")
        minDs_calc = []
        for kw in range(4):
            mk = (degs[kw] + 1) * (degs[kw] + 2) // 2
            md_c = exact_ldlt_strict_pd(cert["G_blocks"][kw], expected_n=3 * mk, label=f"{nm}.G_blocks[{kw}]")
            md_d = strict_finite_float(cert["min_Ds"][kw], f"{nm}.min_Ds[{kw}]")
            require(md_d > 0 and abs(md_d - md_c) <= 1e-9 * max(1.0, abs(md_c)), f"{nm}: min_Ds[{kw}] mismatch")
            minDs_calc.append(md_c)
        minD = min(minDs_calc)

        tgts = {(0,0): {(0,0): r_sos}, (1,1): {(0,0): r_sos}, (2,2): {(0,0): r_sos},
                (0,1): eR_2d, (0,2): eI_2d, (1,2): {}}
        for (p, q), tgt in tgts.items():
            sos = {}
            for kw in range(4):
                ex = [(a, c) for d in range(degs[kw] + 1) for a in range(d + 1) for c in [d - a]]
                mk = len(ex)
                Gk = [[frac(x) for x in row] for row in cert["G_blocks"][kw]]
                blk = {}
                for i, (a1, c1) in enumerate(ex):
                    for j, (a2, c2) in enumerate(ex):
                        g = Gk[p * mk + i][q * mk + j]
                        if g != 0:
                            k = (a1 + a2, c1 + c2)
                            blk[k] = blk.get(k, Fraction(0)) + g
                sos = add2_q(sos, mul2_q(W_list[kw], blk))
            diff = add2_q(tgt, sos, Fraction(-1))
            require(len(diff) == 0, f"{nm}: nonzero 2D polynomial residual at block ({p},{q})")

        # Exact Cauchy-Schwarz harmonic subspace bound per degree l:
        # |sum_{m=0}^l ((U_{lm}(u0)-c_{lm})/nu_{lm}) U_{lm}(r)| <= sqrt((2l+1) * sum_m |U_{lm}(u0)-c_{lm}|^2 / nu_{lm})
        d_coeff = Fraction(0)
        DEN_CS = 10 ** 12
        for l in range(L + 1):
            l_sq = Fraction(0)
            for idx, (ll, mm) in enumerate(lm_list):
                if ll != l: continue
                dr = U_u0[idx] - cR[idx]
                di = -cI[idx]
                l_sq += (dr * dr + di * di) / nu_list[idx]
            val_sq = Fraction(2 * l + 1) * l_sq
            rad_int = math.isqrt(val_sq.numerator * (DEN_CS * DEN_CS) // val_sq.denominator) + 1
            ub_l = Fraction(rad_int, DEN_CS)
            require(ub_l * ub_l >= val_sq, f"{nm}: CS ub_l^2 < (2l+1)*l_sq")
            d_coeff += ub_l * bErr[l]
        q_norm2 = sum((cR[idx] ** 2 + cI[idx] ** 2) / nu_list[idx] for idx in range(len(lm_list)))
    else:
        raise RuntimeError(f"{nm}: unknown cert type {cert['type']}")

    delta_cert = frac(cert["delta_coeff"], f"{nm}.delta_coeff")
    require(delta_cert >= 0 and d_coeff <= delta_cert, f"{nm}: delta_coeff underestimated")
    R_tot = r_sos + epsL + delta_cert
    require(R_tot == frac(cert["R_tot"], f"{nm}.R_tot"), f"{nm}: R_tot field mismatch")
    require(q_norm2 == frac(cert["q_norm2"], f"{nm}.q_norm2"), f"{nm}: q_norm2 field mismatch")
    bracket = Fraction(1) - s_ub * R_tot
    require(bracket > 0, f"{nm}: non-positive bracket")
    df_cert = q_norm2 / (bracket * bracket)
    require(df_cert == frac(cert["df_cert"], f"{nm}.df_cert"), f"{nm}: df_cert mismatch")
    # Strict directed-upward 80-digit dB and DF display bounds (ZERO nearest rounding!)
    df_iv = mp.iv.mpf(df_cert.numerator) / mp.iv.mpf(df_cert.denominator)
    di_lo_q, di_hi_q = iv_endpoints_exact_frac(mp.iv.mpf(10) * mp.iv.log(df_iv) / mp.iv.log(mp.iv.mpf(10)))
    di_decl = strict_finite_float(cert["di_cert_db"], f"{nm}.di_cert_db")
    require(abs(di_decl - float(di_hi_q)) <= 1e-10, f"{nm}: di_cert_db field mismatch ({di_decl} vs {float(di_hi_q)})")
    def _ceil_dec(q, nd):
        sc = 10 ** nd; n = -((-q.numerator * sc) // q.denominator); neg = n < 0; a = -n if neg else n; ip, fp = divmod(a, sc)
        return f"{'-' if neg else ''}{ip}.{fp:0{nd}d}"
    if not run_mc:
        return df_cert
    feas, max_mc = verify_mc_arrays(cert, float(df_cert), n_trials=2000)
    print(f"[PASS] {nm:28s} | DF<={_ceil_dec(df_cert,5):>8s} (<={_ceil_dec(di_hi_q,4):>7s} dB) | feas={feas}/2000 maxMC={10*math.log10(max_mc):7.4f} dB | minD={minD:.1e}")
    return feas

if __name__ == "__main__":
    skip = {"summary.json", "summary_endfire.json", "benchmark_table.json", "lean_flagships.json", "plot_data.json"}
    files = sorted(f for f in glob.glob("certs_exact_q/*.json") if os.path.basename(f) not in skip)
    actual_bns = {os.path.basename(f) for f in files}
    require(actual_bns == set(EXPECTED_CERT_MANIFEST.keys()),
            f"Archived certificate set mismatch: missing={sorted(set(EXPECTED_CERT_MANIFEST)-actual_bns)}, extra={sorted(actual_bns-set(EXPECTED_CERT_MANIFEST))}")
    print("=== READ-ONLY STANDALONE 80-DIGIT MP.IV VERIFIER (ZERO GENERATOR IMPORTS) ===")
    tot_mc = 0
    for f in files:
        tot_mc += verify_cert_readonly(f)
    print(f"ALL {len(files)}/27 ARCHIVED EXACT-Q CERTIFICATES VERIFIED READ-ONLY! Total feasible MC arrays: {tot_mc}/{len(files)*2000} (0 violations)!")
