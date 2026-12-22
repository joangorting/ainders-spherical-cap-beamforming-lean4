"""
Exact-Q 2D Matrix-Putinar Certifier in well-conditioned exact affine coordinates (x, xi),
where z = mid + half * xi, mid = (1+c0)/2, half = (1-c0)/2, so xi in [-1, 1] on S^2(theta_0)!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json, math, time
from fractions import Fraction
import numpy as np
import cvxpy as cp
import mpmath as mp
from certify_exact_q import (
    exact_modal_enclosures, exact_ldlt_pd, exact_cos_deg_rational,
    exact_even_y_harmonics_q, eval_poly2
)

mp.mp.dps = 80

def mul2(A, B):
    out = {}
    for (a1, c1), v1 in A.items():
        if v1 == 0: continue
        for (a2, c2), v2 in B.items():
            if v2 == 0: continue
            k = (a1 + a2, c1 + c2)
            out[k] = out.get(k, Fraction(0)) + v1 * v2
    return {k: v for k, v in out.items() if v != 0}

def add2(A, B, sc=Fraction(1)):
    out = dict(A)
    for k, v in B.items():
        out[k] = out.get(k, Fraction(0)) + sc * v
    return {k: v for k, v in out.items() if v != 0}

def sub_z_to_xi_2d(poly_xz, mid, half, max_deg):
    """Substitute z = mid + half * xi into poly in (x, z), returning poly in (x, xi)."""
    # Precompute powers of (mid + half*xi) in (x, xi)
    z_lin = {(0, 0): mid, (0, 1): half}
    zp = [{(0, 0): Fraction(1)}]
    for _ in range(max_deg):
        zp.append(mul2(zp[-1], z_lin))
    out = {}
    for (a, c), v in poly_xz.items():
        if v == 0: continue
        term = mul2({(a, 0): v}, zp[c])
        out = add2(out, term)
    return out

def exact_solve_linear(M_mat, rhs_vec):
    m = len(rhs_vec)
    A = [list(row) + [rhs_vec[i]] for i, row in enumerate(M_mat)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(A[r][col]))
        assert A[piv][col] != 0, f"Singular at col {col}"
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        for j in range(col, m + 1): A[col][j] /= pv
        for r in range(m):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                for j in range(col, m + 1): A[r][j] -= f * A[col][j]
    return [A[i][m] for i in range(m)]

def certify_endfire_2d_xi(theta0_deg, ka_frac, N, gamma0_frac, L=8, mode="open", margin=5e-5):
    t0 = time.time()
    c0 = exact_cos_deg_rational(theta0_deg)
    mid = (Fraction(1) + c0) / 2
    half = (Fraction(1) - c0) / 2
    b_R, b_I, b_err, eps_L = exact_modal_enclosures(L, ka_frac, mode=mode)
    kappa = Fraction(N) / gamma0_frac
    s_flt = math.sqrt(float(kappa))

    lm_list, U_polys_xz, nu_list, _, _ = exact_even_y_harmonics_q(L)
    n_harm = len(lm_list)
    exps_L = [(a, c) for d in range(L + 1) for a in range(d + 1) for c in [d - a]]
    exp_idx = {e: i for i, e in enumerate(exps_L)}

    U_at_u0 = [eval_poly2(U, Fraction(1), Fraction(0)) for U in U_polys_xz]
    # Convert U_polys to (x, xi) coordinates!
    U_polys_xi = [sub_z_to_xi_2d(U, mid, half, L) for U in U_polys_xz]

    # Sample cap in (x, xi)
    rng = np.random.default_rng(77)
    n_pts = max(8 * n_harm, 800)
    th0_rad = math.acos(float(c0))
    th_s = rng.uniform(0, th0_rad, n_pts)
    ph_s = rng.uniform(0, math.pi, n_pts)
    xs = np.sin(th_s) * np.cos(ph_s)
    zs = np.cos(th_s)
    n_b = n_pts // 4
    th_b = np.linspace(-th0_rad, th0_rad, n_b)
    xs = np.concatenate([xs, np.sin(th_b), np.linspace(-math.sin(th0_rad), math.sin(th0_rad), n_b)])
    zs = np.concatenate([zs, np.cos(th_b), np.full(n_b, float(c0))])
    xis = (zs - float(mid)) / float(half)
    # Also scale x by exact rational sx (e.g. 1/2 for 30 deg, 1 for 60 deg) so tx in [-1, 1] too!
    sx = Fraction(1, 2) if theta0_deg <= 30 else Fraction(1)
    # Wait: let's express basis polynomials as (x / sx)^a * xi^c, i.e., work directly in (tx, xi) where x = sx * tx!
    txs = xs / float(sx)
    N_pts = len(xs)

    def scale_x_to_tx(poly_xxi):
        return {(a, c): v * (sx ** a) for (a, c), v in poly_xxi.items() if v != 0}

    U_polys_tx = [scale_x_to_tx(U) for U in U_polys_xi]

    def eval_monom_tx(deg):
        ex = [(a, c) for d in range(deg + 1) for a in range(d + 1) for c in [d - a]]
        V = np.empty((N_pts, len(ex)), dtype=np.float64)
        for i, (a, c) in enumerate(ex):
            V[:, i] = (txs ** a) * (xis ** c)
        return V, ex

    V_L, _ = eval_monom_tx(L)
    Q_eq, _ = np.linalg.qr(V_L, mode="reduced")

    U_to_mon = np.zeros((n_harm, n_harm), dtype=np.float64)
    for k, poly in enumerate(U_polys_tx):
        for e, v in poly.items():
            U_to_mon[exp_idx[e], k] = float(v)
    U_pts = V_L @ U_to_mon

    b_flt = np.array([float(b_R[l]) + 1j * float(b_I[l]) for l in range(L + 1)], dtype=np.complex128)
    nu_flt = np.array([float(x) for x in nu_list])
    u0_flt = np.array([float(x) for x in U_at_u0])
    w_cplx = np.array([(1j ** l) * b_flt[l] / nu_flt[idx] for idx, (l, m) in enumerate(lm_list)])
    d_coeff = w_cplx * u0_flt

    # Exact Putinar weights in (tx, xi):
    # W0 = 1
    # W1 = 1 - (sx*tx)^2 - (mid + half*xi)^2  (>= 0 since = y^2 on S^2!)
    # W2 = 1 + xi  (>= 0 since z >= c0 <=> xi >= -1!)
    # W3 = (1 + xi) * W1
    w1_xz = {(0,0): Fraction(1), (2,0): Fraction(-1), (0,2): Fraction(-1)}
    W1_tx = scale_x_to_tx(sub_z_to_xi_2d(w1_xz, mid, half, 2))
    W2_tx = {(0,0): Fraction(1), (0,1): Fraction(1)}
    W3_tx = mul2(W2_tx, W1_tx)
    W_defs_tx = [
        ({(0,0): Fraction(1)}, L // 2),
        (W1_tx, (L - 2) // 2),
        (W2_tx, (L - 1) // 2),
        (W3_tx, (L - 3) // 2),
    ]

    # Build direct monomial projections in well-conditioned (tx, xi)!
    W_flt_info = []
    for Wq, dk in W_defs_tx:
        Wk = np.zeros(N_pts)
        for (a, c), v in Wq.items():
            Wk += float(v) * (txs ** a) * (xis ** c)
        Vk, ex_k = eval_monom_tx(dk)
        mk = Vk.shape[1]
        prod = (Wk[:, None, None] * Vk[:, :, None] * Vk[:, None, :]).reshape(N_pts, mk * mk)
        T_proj = Q_eq.T @ prod
        W_flt_info.append((Wq, dk, mk, ex_k, T_proj))

    P_U = Q_eq.T @ U_pts
    ones_proj = Q_eq.T @ np.ones(N_pts)

    # Solve 1: find optimal c_{lm} directly in (tx, xi) monomial basis!
    tau = cp.Variable(nonneg=True)
    c_R_v = cp.Variable(n_harm)
    c_I_v = cp.Variable(n_harm)
    r_tilde = cp.Variable(nonneg=True)
    G_vars = [cp.Variable((3 * mk, 3 * mk), PSD=True) for (_, _, mk, _, _) in W_flt_info]
    e_cR = np.real(d_coeff) * tau - (cp.multiply(np.real(w_cplx), c_R_v) - cp.multiply(np.imag(w_cplx), c_I_v))
    e_cI = np.imag(d_coeff) * tau - (cp.multiply(np.imag(w_cplx), c_R_v) + cp.multiply(np.real(w_cplx), c_I_v))
    sos_p = {(0,0): 0, (1,1): 0, (2,2): 0, (0,1): 0, (0,2): 0, (1,2): 0}
    for Gk, (_, _, mk, _, T_proj) in zip(G_vars, W_flt_info):
        for (p, q) in sos_p:
            sos_p[(p, q)] = sos_p[(p, q)] + T_proj @ cp.vec(Gk[p*mk:(p+1)*mk, q*mk:(q+1)*mk], order="C")
    cons1 = [
        tau * (1.0 - s_flt * float(eps_L)) - s_flt * r_tilde == 1.0,
        sos_p[(0,0)] == ones_proj * r_tilde, sos_p[(1,1)] == ones_proj * r_tilde, sos_p[(2,2)] == ones_proj * r_tilde,
        sos_p[(0,1)] == P_U @ e_cR, sos_p[(0,2)] == P_U @ e_cI, sos_p[(1,2)] == np.zeros(n_harm),
    ]
    prob1 = cp.Problem(cp.Minimize(cp.sum(cp.multiply(1.0 / nu_flt, cp.square(c_R_v) + cp.square(c_I_v)))), cons1)
    prob1.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)

    DEN_C = 10 ** 7
    c_R_q = [Fraction(int(round(float(c_R_v.value[i] / tau.value) * DEN_C)), DEN_C) for i in range(n_harm)]
    c_I_q = [Fraction(int(round(float(c_I_v.value[i] / tau.value) * DEN_C)), DEN_C) for i in range(n_harm)]
    r_opt = float(r_tilde.value / tau.value)
    r_q = Fraction(int(math.ceil((r_opt + margin) * DEN_C)), DEN_C)

    # Step B: Build exact rational eR_tx, eI_tx in Q[tx, xi] + rigorous coeff error
    eR_tx, eI_tx = {}, {}
    delta_coeff = Fraction(0)
    for l in range(L + 1):
        rem = l % 4
        br, bi = [(b_R[l], b_I[l]), (-b_I[l], b_R[l]), (-b_R[l], -b_I[l]), (b_I[l], -b_R[l])][rem]
        l_sq = Fraction(0)
        for idx, (ll, mm) in enumerate(lm_list):
            if ll != l: continue
            dr = U_at_u0[idx] - c_R_q[idx]
            di = -c_I_q[idx]
            l_sq += (dr*dr + di*di) / nu_list[idx]
            inv_nu = Fraction(1) / nu_list[idx]
            eR_tx = add2(eR_tx, U_polys_tx[idx], (br*dr - bi*di) * inv_nu)
            eI_tx = add2(eI_tx, U_polys_tx[idx], (br*di + bi*dr) * inv_nu)
        val_mp = mp.sqrt(mp.mpf(2*l+1) * mp.mpf(l_sq.numerator) / l_sq.denominator)
        ub_q = Fraction(int(mp.ceil(val_mp * (10 ** 10))), 10 ** 10)
        assert ub_q * ub_q >= Fraction(2*l+1) * l_sq
        delta_coeff += ub_q * b_err[l]

    # Step C: Centering SDP directly in (tx, xi) monomial basis -> EVERY G_k is ALREADY strictly PD in the exact monomial basis!
    eR_vec = np.array([float(eR_tx.get(e, Fraction(0))) for e in exps_L])
    eI_vec = np.array([float(eI_tx.get(e, Fraction(0))) for e in exps_L])
    eR_proj_fix = Q_eq.T @ (V_L @ eR_vec)
    eI_proj_fix = Q_eq.T @ (V_L @ eI_vec)

    G_c = [cp.Variable((3 * mk, 3 * mk), symmetric=True) for (_, _, mk, _, _) in W_flt_info]
    lam_v = cp.Variable()
    sos_c = {(0,0): 0, (1,1): 0, (2,2): 0, (0,1): 0, (0,2): 0, (1,2): 0}
    cons2 = [lam_v <= 0.1]
    for Gk, (_, _, mk, _, T_proj) in zip(G_c, W_flt_info):
        cons2.append(Gk - lam_v * np.eye(3 * mk) >> 0)
        for (p, q) in sos_c:
            sos_c[(p, q)] = sos_c[(p, q)] + T_proj @ cp.vec(Gk[p*mk:(p+1)*mk, q*mk:(q+1)*mk], order="C")
    cons2 += [
        sos_c[(0,0)] == ones_proj * float(r_q), sos_c[(1,1)] == ones_proj * float(r_q), sos_c[(2,2)] == ones_proj * float(r_q),
        sos_c[(0,1)] == eR_proj_fix, sos_c[(0,2)] == eI_proj_fix, sos_c[(1,2)] == np.zeros(n_harm),
    ]
    prob2 = cp.Problem(cp.Maximize(lam_v), cons2)
    prob2.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    assert lam_v.value > 1e-7, f"2D (tx,xi) Centering failed: lam={lam_v.value}"

    # Step D: Round G_k directly and project with exact minimum-norm A^T (A A^T)^{-1} res in Q[tx, xi]!
    DEN_G = 10 ** 10
    G_q = []
    for Gk in G_c:
        M = 0.5 * (Gk.value + Gk.value.T)
        n3 = M.shape[0]
        Q_m = [[Fraction(0)] * n3 for _ in range(n3)]
        for i in range(n3):
            for j in range(i, n3):
                v = Fraction(int(round(float(M[i, j]) * DEN_G)), DEN_G)
                Q_m[i][j] = v; Q_m[j][i] = v
        G_q.append(Q_m)

    W_prods = []
    for (Wq, dk, mk, ex_k, _) in W_flt_info:
        prods = {}
        for i in range(mk):
            ai, ci = ex_k[i]
            for j in range(i, mk):
                aj, cj = ex_k[j]
                p_poly = mul2(Wq, {(ai + aj, ci + cj): Fraction(1)})
                prods[(i, j)] = [p_poly.get(e, Fraction(0)) for e in exps_L]
        W_prods.append(prods)

    tgt_2d = {
        (0,0): [r_q if e == (0,0) else Fraction(0) for e in exps_L],
        (1,1): [r_q if e == (0,0) else Fraction(0) for e in exps_L],
        (2,2): [r_q if e == (0,0) else Fraction(0) for e in exps_L],
        (0,1): [eR_tx.get(e, Fraction(0)) for e in exps_L],
        (0,2): [eI_tx.get(e, Fraction(0)) for e in exps_L],
        (1,2): [Fraction(0)] * n_harm,
    }

    for (p, q_blk), tgt in tgt_2d.items():
        vars_info, cols_q = [], []
        for k_w, (_, _, mk, _, _) in enumerate(W_flt_info):
            prods = W_prods[k_w]
            if p == q_blk:
                for i in range(mk):
                    for j in range(i, mk):
                        mult = Fraction(1) if i == j else Fraction(2)
                        vars_info.append((k_w, i, j))
                        cols_q.append([mult * v for v in prods[(i, j)]])
            else:
                for i in range(mk):
                    for j in range(mk):
                        ii, jj = (i, j) if i <= j else (j, i)
                        vars_info.append((k_w, i, j))
                        cols_q.append(prods[(ii, jj)])
        cur = [Fraction(0)] * n_harm
        for idx, (k_w, i, j) in enumerate(vars_info):
            mk = W_flt_info[k_w][2]
            val = G_q[k_w][p*mk + i][q_blk*mk + j]
            if val != 0:
                col = cols_q[idx]
                for r_i in range(n_harm):
                    if col[r_i] != 0: cur[r_i] += val * col[r_i]
        res = [tgt[r_i] - cur[r_i] for r_i in range(n_harm)]

        # Exact minimum-norm projection: AAT (45x45 exact rational) -> lam -> dx = A^T lam!
        # Wait: A has rational entries with small denominators, so AAT takes ~0.1s!
        # Even faster: use ONLY columns from W0 (unit monomials!) which already span ALL of Q[tx,xi]_{<=L}!
        # Wait: CHECK THAT!! W0 = 1 has basis deg L//2 = 4, and products of deg <= 4 monomials span ALL monomials of deg <= 8!
        # So EVERY monomial of deg <= L is ALREADY hit by W0 ALONE (with 1-hot entries = 0 or 1 or 2!!)!
        # THEREFORE WE DON'T EVEN NEED GAUSSIAN ELIMINATION — WE CAN LITERALLY ABSORB EACH MONOMIAL RESIDUAL DIRECTLY INTO W0 IN O(1)!!
        # CHECK THAT!! For each monomial e = (a, c) with a + c <= L, find ALL pairs (i, j) in W0 (ex_k of deg <= L//2) with ex_k[i] + ex_k[j] == e,
        # and split res[e] equally among those pairs!!
        # ZERO MATRIX INVERSION!! TINY DENOMINATORS!! < 0.001 SECONDS!!
        mk0 = W_flt_info[0][2]
        ex0 = W_flt_info[0][3]
        for r_i, e in enumerate(exps_L):
            rem = res[r_i]
            if rem == 0: continue
            if p == q_blk:
                pairs = [(i, j) for i in range(mk0) for j in range(i, mk0) if (ex0[i][0]+ex0[j][0], ex0[i][1]+ex0[j][1]) == e]
                # sum of (1 if i==j else 2) over pairs
                tot_w = sum(1 if i == j else 2 for (i, j) in pairs)
                assert tot_w > 0, f"Monomial {e} not hit by W0!"
                dx = rem / Fraction(tot_w)
                for (i, j) in pairs:
                    G_q[0][p*mk0 + i][q_blk*mk0 + j] += dx
                    if i != j:
                        G_q[0][p*mk0 + j][q_blk*mk0 + i] += dx
            else:
                pairs = [(i, j) for i in range(mk0) for j in range(mk0) if (ex0[i][0]+ex0[j][0], ex0[i][1]+ex0[j][1]) == e]
                assert len(pairs) > 0, f"Monomial {e} not hit by W0!"
                dx = rem / Fraction(len(pairs))
                for (i, j) in pairs:
                    G_q[0][p*mk0 + i][q_blk*mk0 + j] += dx
                    G_q[0][q_blk*mk0 + j][p*mk0 + i] += dx

    # Exact rational LDL^T verification of ALL 4 Putinar Gram matrices!
    min_Ds = []
    for k_w, Gq in enumerate(G_q):
        ok, _, Dk = exact_ldlt_pd(Gq)
        assert ok, f"2D Exact rational LDL^T failed on block {k_w}! (lam_center={lam_v.value})"
        min_Ds.append(float(min(Dk)))

    R_tot = r_q + eps_L + delta_coeff
    q_norm2 = sum((c_R_q[i]**2 + c_I_q[i]**2) / nu_list[i] for i in range(n_harm))
    s_mp = mp.sqrt(mp.mpf(kappa.numerator) / mp.mpf(kappa.denominator))
    s_ub = Fraction(int(mp.ceil(s_mp * (10 ** 14))), 10 ** 14)
    assert s_ub * s_ub >= kappa
    bracket = Fraction(1) - s_ub * R_tot
    assert bracket > 0
    df_cert_q = q_norm2 / (bracket ** 2)
    di_cert_db = 10.0 * math.log10(float(df_cert_q))

    return {
        "type": "endfire_2d_matrix_putinar_tx_xi",
        "mode": mode,
        "theta0_deg": theta0_deg,
        "psi_deg": 90,
        "c0": [c0.numerator, c0.denominator],
        "sx": [sx.numerator, sx.denominator],
        "ka": [ka_frac.numerator, ka_frac.denominator],
        "N": N,
        "gamma0": [gamma0_frac.numerator, gamma0_frac.denominator],
        "L": L,
        "b_R": [[x.numerator, x.denominator] for x in b_R],
        "b_I": [[x.numerator, x.denominator] for x in b_I],
        "b_err": [[x.numerator, x.denominator] for x in b_err],
        "eps_L": [eps_L.numerator, eps_L.denominator],
        "delta_coeff": [delta_coeff.numerator, delta_coeff.denominator],
        "c_R": [[x.numerator, x.denominator] for x in c_R_q],
        "c_I": [[x.numerator, x.denominator] for x in c_I_q],
        "r_sos": [r_q.numerator, r_q.denominator],
        "R_tot": [R_tot.numerator, R_tot.denominator],
        "s_ub": [s_ub.numerator, s_ub.denominator],
        "q_norm2": [q_norm2.numerator, q_norm2.denominator],
        "df_cert": [df_cert_q.numerator, df_cert_q.denominator],
        "di_cert_db": di_cert_db,
        "min_Ds": min_Ds,
        "G_blocks": [[[[x.numerator, x.denominator] for x in row] for row in Gq] for Gq in G_q],
        "runtime_s": round(time.time() - t0, 3),
    }

if __name__ == "__main__":
    suite_2d = [
        ("end_open_30_ka1_N2_g1",  "open",  30, Fraction(1), 2, Fraction(1), 8),
        ("end_open_30_ka1_N4_g1",  "open",  30, Fraction(1), 4, Fraction(1), 8),
        ("end_open_30_ka2_N4_g1",  "open",  30, Fraction(2), 4, Fraction(1), 8),
        ("end_open_60_ka1_N4_g1",  "open",  60, Fraction(1), 4, Fraction(1), 8),
        ("end_open_60_ka2_N8_g2",  "open",  60, Fraction(2), 8, Fraction(2), 8),
        ("end_rigid_30_ka1_N2_g1", "rigid", 30, Fraction(1), 2, Fraction(1), 8),
        ("end_rigid_30_ka1_N4_g1", "rigid", 30, Fraction(1), 4, Fraction(1), 8),
        ("end_rigid_60_ka2_N8_g2", "rigid", 60, Fraction(2), 8, Fraction(2), 8),
    ]
    print("=== GENERATING 8 EXACT-Q 2D MATRIX-PUTINAR CERTIFICATES (tx, xi) ===", flush=True)
    for name, mode, th0, ka, N, g0, L in suite_2d:
        cert = certify_endfire_2d_xi(th0, ka, N, g0, L=L, mode=mode)
        with open(f"certs_exact_q/{name}.json", "w") as f:
            json.dump(cert, f)
        print(f"[2D OK] {name:24s} | DF<={math.ceil(float(Fraction(*cert['df_cert']))*1e5)/1e5:8.5f} (<={math.ceil(cert['di_cert_db']*1e4)/1e4:7.4f} dB) | minD={[f'{x:.1e}' for x in cert['min_Ds']]} | {cert['runtime_s']:.2f}s", flush=True)

    # Rebuild full 20-entry summary.json
    import glob
    summary = []
    for path in sorted(glob.glob("certs_exact_q/*.json")):
        if os.path.basename(path) in {"summary.json", "summary_endfire.json", "benchmark_table.json", "lean_flagships.json", "plot_data.json"} or os.path.basename(path).startswith(("full_", "lean_")): continue
        c = json.load(open(path))
        nm = os.path.basename(path).replace(".json", "")
        summary.append({k: c[k] for k in ["type","mode","theta0_deg","psi_deg","ka","N","gamma0","L","di_cert_db","df_cert","eps_L","delta_coeff","r_sos","runtime_s"]} | {"name": nm})
    with open("certs_exact_q/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Rebuilt certs_exact_q/summary.json with {len(summary)} certificates!", flush=True)
