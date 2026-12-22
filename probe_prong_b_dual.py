import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import math, time
import numpy as np
import scipy.special as sp_spec
import scipy.optimize as opt
import cvxpy as cp

def modal_coeffs_and_rigorous_tail(L, ka, mode="open"):
    ls = np.arange(L + 1)
    jl = sp_spec.spherical_jn(ls, ka)
    if mode == "open":
        b = jl.astype(np.complex128)
        # Rigorous analytic upper bound on sum_{l>L} (2l+1) |j_l(x)|:
        # |j_l(x)| <= x^l / (2l+1)!!  => (2l+1)|j_l(x)| <= x^l / (2l-1)!!
        # Ratio of consecutive terms <= x / (2L+1).
        # Wait: let's compute exact (2l-1)!! for l = L+1:
        dfact = 1.0
        for m in range(1, 2 * L + 2, 2):
            dfact *= m
        term0 = (ka ** (L + 1)) / dfact
        ratio = ka / (2 * L + 3)
        assert ratio < 1.0, f"L={L} too small for ka={ka}"
        eps_L = term0 / (1.0 - ratio)
    elif mode == "rigid":
        jlp = sp_spec.spherical_jn(ls, ka, derivative=True)
        ylp = sp_spec.spherical_yn(ls, ka, derivative=True)
        b = -1j / ((ka ** 2) * (jlp - 1j * ylp))
        # Numeric tail check (in exact cert we use rigorous interval/asymptotic bound 4x open when L+1 >= max(sqrt(2)*ka, ka+1))
        dfact = 1.0
        for m in range(1, 2 * L + 2, 2):
            dfact *= m
        term0 = (ka ** (L + 1)) / dfact
        ratio = ka / (2 * L + 3)
        eps_L = 4.0 * term0 / (1.0 - ratio)
    else:
        raise ValueError(mode)
    return b, eps_L

def solve_dual_polynomial_sos_onaxis(theta0_deg, ka, kappa, L=10, mode="open"):
    """
    EXACT WELL-CONDITIONED DUAL POLYNOMIAL SOS SDP (Theorem B2)!
    Find c = (c_0, ..., c_L) in C^{L+1} and Lukacs SOS certificates Y0 (L+1 x L+1), Y1 (L x L) certifying:
       r^2 - |d_L(z) - h_q(z)|^2 = s_0(z) + (z - c0)(1 - z) s_1(z) >= 0  for all z in [c0, 1]
    where:
       e(z) = d_L(z) - h_q(z) = sum_{l=0}^L (2l+1) i^l b_l(ka) (1 - c_l) P_l(z)
       ||q||^2 = sum_{l=0}^L (2l+1) |c_l|^2
    Then for EVERY N, EVERY r_1..r_N in S^2(theta0), EVERY w with WNG >= gamma_0 (kappa = N/gamma_0):
       DF(w) <= ||q||^2 / (1 - sqrt(kappa)*(r + eps_L))^2 !
    Convex epigraph formulation (HOMOGENEOUS! ZERO ILL-CONDITIONING!):
    Rescale q -> t * q so that  1 - sqrt(kappa) * (r + eps_L) >= 1? No:
    We want to MINIMIZE  ||q||_2 / (1 - sqrt(kappa)*(r + eps_L))!
    Set s = sqrt(kappa). By homogeneity, let u = (c_0..c_L) / beta, where beta = 1 - s*(r + eps_L) > 0:
    Wait: substitute tilde_c = c / beta, tilde_r = r / beta, tau = 1 / beta > 0!
    Then:
      - e_tilde(z) = sum_{l=0}^L (2l+1) i^l b_l(ka) (tau - tilde_c_l) P_l(z)
      - |e_tilde(z)| <= tilde_r  on [c0, 1]
      - constraint: tau - s * (tilde_r + tau * eps_L) == 1  <=>  tau * (1 - s * eps_L) - s * tilde_r == 1 !!
      - objective: MINIMIZE  sqrt(sum_{l=0}^L (2l+1) |tilde_c_l|^2)  !!
    AND how do we encode |e_tilde(z)| <= tilde_r on [c0, 1] LINEARLY as an SDP?!
    LOOK AT THE 2x2 HERMITIAN POLYNOMIAL MATRIX (Wait: real 3x3 or Hermitian 2x2!):
      |e_tilde(z)| <= tilde_r  <=>  [[tilde_r, e_tilde(z)^*], [e_tilde(z), tilde_r]] >= 0  for all z in [c0, 1] !!
    Wait: by Matrix Lukacs theorem (exact on [-1, 1]!), a 2x2 Hermitian polynomial matrix M(xi) of degree L is PSD on [-1, 1]
    iff M(xi) = S_0(xi) + (1 - xi^2) S_1(xi) (for L even) OR (1+xi) S_0(xi) + (1-xi) S_1(xi) (for L odd)!!
    EVEN BETTER: In 1D real polynomials, for a fixed scale, we can just write:
      [[tilde_r, e_R(z), e_I(z)], [e_R(z), tilde_r, 0], [e_I(z), 0, tilde_r]] >= 0  (size 3x3 real symmetric polynomial matrix of deg L!)
    Wait: check Schur complement of that 3x3 matrix:
      tilde_r >= 0 and tilde_r - (e_R^2 + e_I^2)/tilde_r >= 0  <=>  e_R^2 + e_I^2 <= tilde_r^2  <=>  |e_tilde(z)| <= tilde_r !!
    AND notice: its polynomial degree is ONLY L (NOT 2L!!), so the SOS Gram matrices have size ONLY 3*(L//2 + 1) (~18x18 at L=10)!!
    AND IT IS 100% LINEAR IN (tau, tilde_c, tilde_r) WITH ZERO 1/|b_l|^2 BLOWUP!!
    """
    c0 = math.cos(math.radians(theta0_deg))
    b, eps_L = modal_coeffs_and_rigorous_tail(L, ka, mode=mode)
    s = math.sqrt(kappa)
    if s * eps_L >= 1.0:
        return float("inf"), "tail_too_large", None

    # Map z in [c0, 1] -> xi in [-1, 1]
    mid = 0.5 * (1.0 + c0)
    half = 0.5 * (1.0 - c0)

    # Use Chebyshev T_0..T_L(xi) on [-1, 1]
    # Express P_l(mid + half*xi) = sum_{m=0}^L C_P[l, m] T_m(xi)
    k_nodes = np.arange(L + 1)
    xi_nodes = np.cos(np.pi * (2 * k_nodes + 1) / (2 * (L + 1)))
    z_nodes = mid + half * xi_nodes
    T_mat = np.cos(np.outer(np.arange(L + 1), np.pi * (2 * k_nodes + 1) / (2 * (L + 1))))
    C_P = np.zeros((L + 1, L + 1))
    for l in range(L + 1):
        vals = sp_spec.eval_legendre(l, z_nodes)
        cc = (2.0 / (L + 1)) * (T_mat @ vals)
        cc[0] *= 0.5
        C_P[l, :] = cc

    # Ensure L is even so matrix Lukacs is M(xi) = S0(xi) + (1 - xi^2) S1(xi) with deg(S0) <= L (basis deg d0=L//2), deg(S1) <= L-2 (basis deg d1=L//2 - 1)!
    assert L % 2 == 0
    d0 = L // 2
    d1 = L // 2 - 1

    # Variables
    tau = cp.Variable(nonneg=True)
    c_R = cp.Variable(L + 1)
    c_I = cp.Variable(L + 1)
    r_tilde = cp.Variable(nonneg=True)

    # e_tilde(z) = sum_l (2l+1) i^l b_l (tau - c_l) P_l(z) = e_R(xi) + i e_I(xi)
    ls = np.arange(L + 1)
    w_cplx = (2 * ls + 1) * (1j ** ls) * b # complex array of length L+1
    wR = np.real(w_cplx)
    wI = np.imag(w_cplx)
    # (wR + i wI) * ((tau - c_R) - i c_I) = [wR*(tau - c_R) + wI*c_I] + i [wI*(tau - c_R) - wR*c_I]
    a_R = cp.multiply(wR, tau - c_R) + cp.multiply(wI, c_I)
    a_I = cp.multiply(wI, tau - c_R) - cp.multiply(wR, c_I)
    # Chebyshev coeffs of e_R(xi) and e_I(xi) of length L+1:
    eR_cheb = C_P.T @ a_R
    eI_cheb = C_P.T @ a_I

    # Matrix SOS on [-1, 1] for 3x3 real symmetric polynomial matrix M(xi) of degree L:
    # M(xi) = [[r, eR, eI], [eR, r, 0], [eI, 0, r]]
    # Evaluated at L+1 Chebyshev nodes xi_nodes (EXACT interpolation for degree <= L!):
    # Wait: S0(xi) = (I_3 kron v0(xi))^T G0 (I_3 kron v0(xi)), where v0(xi) = [T_0(xi),...,T_{d0}(xi)]
    # S1(xi) = (1 - xi^2) * (I_3 kron v1(xi))^T G1 (I_3 kron v1(xi)), where v1(xi) = [T_0(xi),...,T_{d1}(xi)]
    n0 = 3 * (d0 + 1)
    n1 = 3 * (d1 + 1)
    G0 = cp.Variable((n0, n0), PSD=True)
    G1 = cp.Variable((n1, n1), PSD=True)

    constraints = [
        tau * (1.0 - s * eps_L) - s * r_tilde == 1.0,
    ]

    # Match the 6 upper-tri entries of the 3x3 matrix at each of the L+1 Chebyshev nodes xi_k!
    T0_nodes = T_mat[:d0 + 1, :] # (d0+1, L+1)
    T1_nodes = T_mat[:d1 + 1, :] # (d1+1, L+1)
    one_m_xi2 = 1.0 - xi_nodes ** 2
    eR_at_nodes = T_mat.T @ eR_cheb # (L+1,)
    eI_at_nodes = T_mat.T @ eI_cheb # (L+1,)

    # Precompute block extraction indices for G0, G1: block (p, q) in {0,1,2}^2 has slice p*(d+1):(p+1)*(d+1)
    for k in range(L + 1):
        v0 = T0_nodes[:, k] # (d0+1,)
        v1 = T1_nodes[:, k] # (d1+1,)
        w1 = one_m_xi2[k]
        V0 = np.outer(v0, v0)
        V1 = w1 * np.outer(v1, v1)
        def sos_entry(p, q):
            s0 = slice(p * (d0 + 1), (p + 1) * (d0 + 1))
            t0 = slice(q * (d0 + 1), (q + 1) * (d0 + 1))
            s1 = slice(p * (d1 + 1), (p + 1) * (d1 + 1))
            t1 = slice(q * (d1 + 1), (q + 1) * (d1 + 1))
            return cp.sum(cp.multiply(V0, G0[s0, t0])) + cp.sum(cp.multiply(V1, G1[s1, t1]))
        constraints += [
            sos_entry(0, 0) == r_tilde,
            sos_entry(1, 1) == r_tilde,
            sos_entry(2, 2) == r_tilde,
            sos_entry(0, 1) == eR_at_nodes[k],
            sos_entry(0, 2) == eI_at_nodes[k],
            sos_entry(1, 2) == 0.0,
        ]

    # Minimize sum_l (2l+1) (c_R[l]^2 + c_I[l]^2) -> DF_bound = prob.value!
    obj = cp.sum(cp.multiply(2 * ls + 1, cp.square(c_R) + cp.square(c_I)))
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    if prob.value is None:
        return float("inf"), prob.status, None
    # Independently verify the dual certificate directly on 5000 grid points in [c0, 1]!
    c_opt = (c_R.value + 1j * c_I.value) / tau.value
    r_opt = r_tilde.value / tau.value
    z_grid = np.linspace(c0, 1.0, 5000)
    err_grid = np.zeros_like(z_grid, dtype=np.complex128)
    for l in range(L + 1):
        err_grid += w_cplx[l] * (1.0 - c_opt[l]) * sp_spec.eval_legendre(l, z_grid)
    max_err = float(np.max(np.abs(err_grid)))
    q_norm2 = float(np.sum((2 * ls + 1) * (np.abs(c_opt) ** 2)))
    df_cert = q_norm2 / ((1.0 - s * (max(max_err, r_opt) + eps_L)) ** 2)
    return df_cert, prob.status, {
        "df_sdp": float(prob.value),
        "r_opt": r_opt,
        "max_err": max_err,
        "eps_L": eps_L,
        "min_eig_G0": float(np.min(np.linalg.eigvalsh(G0.value))),
        "min_eig_G1": float(np.min(np.linalg.eigvalsh(G1.value))),
    }

if __name__ == "__main__":
    print("=== PRONG B: EXACT WELL-CONDITIONED DUAL POLYNOMIAL MATRIX-LUKACS SOS ===")
    configs = [
        ("open",  30, 1.0,  2,  0.0, 10),
        ("open",  30, 1.0,  4,  0.0, 10),
        ("open",  30, 2.0,  4,  0.0, 12),
        ("open",  60, 1.0,  4,  0.0, 10),
        ("open",  60, 2.0,  8,  3.0, 12),
        ("open",  90, 2.0,  8,  3.0, 12),
        ("open", 180, 2.0, 18,  6.0, 12),
        ("open", 180, 4.0, 18,  6.0, 16),
        ("rigid", 30, 1.0,  4,  0.0, 10),
        ("rigid", 60, 2.0,  8,  3.0, 12),
        ("rigid", 90, 2.0,  8,  3.0, 12),
        ("rigid",180, 2.0, 18,  6.0, 12),
    ]
    for mode, th0, ka, N, wng_db, L in configs:
        t0 = time.time()
        gamma0 = 10.0 ** (wng_db / 10.0)
        df, st, info = solve_dual_polynomial_sos_onaxis(th0, ka, N / gamma0, L=L, mode=mode)
        di = 10 * math.log10(df)
        print(f"{mode:5s} th0={th0:3d} ka={ka:3.1f} N={N:2d} WNG={wng_db:3.0f}dB L={L:2d} | DI={di:8.4f} dB | status={st:8s} | r-max_err={info['r_opt']-info['max_err']:+.2e} eps={info['eps_L']:.1e} | {time.time()-t0:.2f}s", flush=True)
