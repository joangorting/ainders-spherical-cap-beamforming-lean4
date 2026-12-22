import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import math, time
import numpy as np
import scipy.special as sp_spec
import scipy.optimize as opt
import cvxpy as cp
from probe_prong_b_dual import modal_coeffs_and_rigorous_tail
from probe_cap_beamforming import physical_array_df_wng

def real_sph_harm_even_y(L, x, y, z):
    """
    Evaluate all y-even orthonormal (w.r.t. uniform measure dOmega/(4*pi)) real spherical harmonics
    of degree l=0..L, m=0..l on unit vectors (x, y, z):
      phi_{l,0}(x,y,z) = sqrt(2l+1) P_l(z)
      phi_{l,m}(x,y,z) = sqrt(2*(2l+1)*(l-m)!/(l+m)!) * P_l^m(z) * (r_xy^m cos(m*phi)) / r_xy^m
    Notice: (r_xy)^m cos(m*phi) = Re((x + i y)^m) is a POLYNOMIAL in (x, y) (even in y)!
    And P_l^m(z) / (1 - z^2)^{m/2} = (-1)^m d^m/dz^m P_l(z) is a POLYNOMIAL in z!
    So EVERY phi_{l,m}(x,y,z) is an EXACT polynomial of degree l in (x, y, z), even in y!
    """
    # Use theta, phi from (x, y, z)
    N = len(x)
    th = np.arccos(np.clip(z, -1.0, 1.0))
    ph = np.arctan2(y, x)
    # List of (l, m) pairs
    lm_list = [(l, m) for l in range(L + 1) for m in range(l + 1)]
    Phi = np.empty((N, len(lm_list)), dtype=np.float64)
    for idx, (l, m) in enumerate(lm_list):
        # scipy.special.sph_harm_y(l, m, th, ph) in scipy 1.15+: standard orthonormal Y_lm (int |Y|^2 dOmega = 1)
        # Note: Y_{l,m}(th, ph) = c_{lm} P_l^m(cos th) e^{i m ph}; Re(Y_{l,m}) has norm 1/sqrt(2) for m>0, 1 for m=0.
        Y = sp_spec.sph_harm_y(l, m, th, ph)
        if m == 0:
            Phi[:, idx] = math.sqrt(4.0 * math.pi) * np.real(Y)
        else:
            Phi[:, idx] = math.sqrt(8.0 * math.pi) * np.real(Y)
    return Phi, lm_list

def monomial_even_y_sphere_basis(deg, x, y, z):
    """
    Basis for polynomials on S^2 = {x^2+y^2+z^2=1} of degree <= deg that are EVEN in y.
    Since y^2 = 1 - x^2 - z^2 on S^2, EVERY y-even polynomial on S^2 of degree <= deg
    is uniquely a polynomial in (x, z) of total degree <= deg!
    WAIT A SECOND! CHECK THAT!
    Any monomial x^a y^{2b} z^c with a + 2b + c <= deg reduces via y^2 = 1 - x^2 - z^2
    to a polynomial in (x, z) of total degree <= deg!
    Dimension = (deg+1)*(deg+2)/2 -- EXACTLY matches the number of y-even spherical harmonics of degree <= deg!
    """
    exps = [(a, c) for d in range(deg + 1) for a in range(d + 1) for c in [d - a]]
    V = np.empty((len(x), len(exps)), dtype=np.float64)
    for idx, (a, c) in enumerate(exps):
        V[:, idx] = (x ** a) * (z ** c)
    return V, exps

def solve_endfire_cap_sos(theta0_deg, psi_deg, ka, kappa, L=8, mode="open"):
    """
    EXACT 2D Putinar SOS SDP on spherical cap S^2(theta_0) for ARBITRARY steering angle psi_deg
    (psi=0: broadside/on-axis; psi=90: ENDFIRE u0 = e_x, behind-the-ear hearing aid!).
    Because the cap z >= c0 and look vector u0 = (sin psi, 0, cos psi) are BOTH symmetric under y -> -y,
    reducing y^2 = 1 - x^2 - z^2 maps S^2(theta_0) / {y -> -y} EXACTLY onto the 2D circular-segment disk:
       D(c0) = { (x, z) in R^2 : 1 - x^2 - z^2 >= 0,  z - c0 >= 0 } !
    So the 3x3 matrix Putinar SOS certificate on D(c0) is:
       M(x, z) = [[r, e_R, e_I], [e_R, r, 0], [e_I, 0, r]]
               = S_0(x, z) + (1 - x^2 - z^2) S_1(x, z) + (z - c0) S_2(x, z) + (z - c0)(1 - x^2 - z^2) S_3(x, z)
    Wait: S_0 (deg <= L), S_1 (deg <= L-2), S_2 (deg <= L-1 -> basis deg (L-2)//2 for even L? wait: deg(z-c0)=1 so basis deg <= (L-1)//2 = L//2 - 1),
    and we can ALSO include (1 - z) or just (1 - x^2 - z^2) and (z - c0) (note (1-x^2-z^2) >= 0 already implies z <= 1!).
    """
    c0 = math.cos(math.radians(theta0_deg))
    psi = math.radians(psi_deg)
    u0 = np.array([math.sin(psi), 0.0, math.cos(psi)])
    b, eps_L = modal_coeffs_and_rigorous_tail(L, ka, mode=mode)
    s = math.sqrt(kappa)
    if s * eps_L >= 1.0:
        return float("inf"), "tail_too_large", None

    # Sample D(c0) densely for exact orthonormal polynomial projection of degree <= L in (x, z)
    n_harm = (L + 1) * (L + 2) // 2
    rng = np.random.default_rng(77)
    n_pts = max(8 * n_harm, 800)
    # Sample (x, z) in D(c0): z in [c0, 1], x in [-sqrt(1-z^2), sqrt(1-z^2)]
    # Mix Chebyshev nodes in z and boundary points on x^2+z^2=1 and z=c0
    th_s = rng.uniform(0, math.radians(theta0_deg), n_pts)
    ph_s = rng.uniform(0, math.pi, n_pts)
    xs = np.sin(th_s) * np.cos(ph_s)
    ys = np.sin(th_s) * np.sin(ph_s)
    zs = np.cos(th_s)
    # Add boundary points on circle x^2+z^2=1 (y=0) and rim z=c0
    n_b = n_pts // 4
    th_b = np.linspace(-math.radians(theta0_deg), math.radians(theta0_deg), n_b)
    xs = np.concatenate([xs, np.sin(th_b), np.linspace(-math.sin(math.radians(theta0_deg)), math.sin(math.radians(theta0_deg)), n_b)])
    zs = np.concatenate([zs, np.cos(th_b), np.full(n_b, c0)])
    ys = np.sqrt(np.maximum(0.0, 1.0 - xs**2 - zs**2))
    N_pts = len(xs)

    # Orthonormal basis Q_eq (N_pts x n_harm) for polynomials in (x, z) of degree <= L
    V_L, _ = monomial_even_y_sphere_basis(L, xs, ys, zs)
    Q_eq, _ = np.linalg.qr(V_L, mode="reduced") # (N_pts, n_harm)

    # Evaluate y-even spherical harmonics on sample points and at look direction u0!
    Phi_pts, lm_list = real_sph_harm_even_y(L, xs, ys, zs) # (N_pts, n_harm)
    Phi_u0, _ = real_sph_harm_even_y(L, np.array([u0[0]]), np.array([u0[1]]), np.array([u0[2]]))
    Phi_u0 = Phi_u0[0] # (n_harm,)

    # Note: d_L(r) = sum_{l,m} i^l b_l(ka) phi_{l,m}(u0) phi_{l,m}(r)
    # Wait: check! By addition theorem, (2l+1) P_l(r . u0) = sum_{m} phi_{l,m}(u0) phi_{l,m}(r) (since y_u0 = 0, odd-y harmonics vanish at u0!).
    # And ||q||^2 = sum_{l,m} |c_{l,m}|^2, h_q(r) = sum_{l,m} i^l b_l(ka) c_{l,m} phi_{l,m}(r)!
    # Check at u0 = e_z: phi_{l,0}(e_z) = sqrt(2l+1), so d_L(r) = sum_l i^l b_l sqrt(2l+1) (sqrt(2l+1) P_l(z)) = sum_l (2l+1) i^l b_l P_l(z). EXACT!
    w_cplx = np.array([(1j ** l) * b[l] for (l, m) in lm_list], dtype=np.complex128)
    d_coeff = w_cplx * Phi_u0 # coefficient of phi_{l,m}(r) in d_L(r)

    # Decision variables (homogeneous scaling by tau = 1/beta):
    tau = cp.Variable(nonneg=True)
    c_R = cp.Variable(n_harm)
    c_I = cp.Variable(n_harm)
    r_tilde = cp.Variable(nonneg=True)

    # e_tilde(r) = sum_{lm} (tau * d_coeff[lm] - w_cplx[lm] * c[lm]) * phi_{lm}(r)
    # Real/Imag coefficients of phi_{lm}(r):
    e_coeff_R = np.real(d_coeff) * tau - (cp.multiply(np.real(w_cplx), c_R) - cp.multiply(np.imag(w_cplx), c_I))
    e_coeff_I = np.imag(d_coeff) * tau - (cp.multiply(np.imag(w_cplx), c_R) + cp.multiply(np.real(w_cplx), c_I))
    # Project onto Q_eq (n_harm equations!):
    P_phi = Q_eq.T @ Phi_pts # (n_harm, n_harm)
    eR_proj = P_phi @ e_coeff_R
    eI_proj = P_phi @ e_coeff_I
    ones_proj = Q_eq.T @ np.ones(N_pts) # (n_harm,)

    # Putinar weights on D(c0) = {1 - x^2 - z^2 >= 0, z - c0 >= 0}:
    # W0 = 1 (deg 0 -> basis deg d0 = L//2)
    # W1 = 1 - x^2 - z^2 (deg 2 -> basis deg d1 = (L-2)//2)
    # W2 = z - c0 (deg 1 -> basis deg d2 = (L-1)//2)
    # W3 = (z - c0)*(1 - x^2 - z^2) (deg 3 -> basis deg d3 = (L-3)//2)
    W_list = [
        (np.ones(N_pts), L // 2),
        (1.0 - xs**2 - zs**2, (L - 2) // 2),
        (zs - c0, (L - 1) // 2),
    ]
    if L >= 4:
        W_list.append(((zs - c0) * (1.0 - xs**2 - zs**2), (L - 3) // 2))

    # Build orthonormalized basis for each weight, and 3x3 matrix Gram blocks G_k!
    G_vars = []
    # Precompute projection tensors: for each weight k and basis size m_k,
    # sum_{i,j} (G_k[p,q])_{ij} (W_k * phi_i * phi_j) projected onto Q_eq!
    # Vectorize cleanly via matrix multiply!
    sos_proj = {(0,0): 0, (1,1): 0, (2,2): 0, (0,1): 0, (0,2): 0, (1,2): 0}
    for Wk, dk in W_list:
        Vk, _ = monomial_even_y_sphere_basis(dk, xs, ys, zs)
        mk = Vk.shape[1]
        # Orthogonalize Vk weighted by sqrt(Wk)
        sw = np.sqrt(np.maximum(Wk, 0.0))[:, None]
        _, Rk = np.linalg.qr(Vk * sw, mode="reduced")
        Phik = np.linalg.solve(Rk.T, Vk.T).T # (N_pts, mk)
        Gk = cp.Variable((3 * mk, 3 * mk), PSD=True)
        G_vars.append(Gk)
        # Precompute projection matrix T_proj of shape (n_harm, mk*mk):
        # column (i*mk + j) is Q_eq.T @ (Wk * Phik[:, i] * Phik[:, j])
        prod = (Wk[:, None, None] * Phik[:, :, None] * Phik[:, None, :]).reshape(N_pts, mk * mk)
        T_proj = Q_eq.T @ prod # (n_harm, mk*mk)
        for (p, q) in sos_proj:
            blk = Gk[p*mk:(p+1)*mk, q*mk:(q+1)*mk]
            sos_proj[(p, q)] = sos_proj[(p, q)] + T_proj @ cp.vec(blk, order="C")

    constraints = [
        tau * (1.0 - s * eps_L) - s * r_tilde == 1.0,
        sos_proj[(0, 0)] == ones_proj * r_tilde,
        sos_proj[(1, 1)] == ones_proj * r_tilde,
        sos_proj[(2, 2)] == ones_proj * r_tilde,
        sos_proj[(0, 1)] == eR_proj,
        sos_proj[(0, 2)] == eI_proj,
        sos_proj[(1, 2)] == np.zeros(n_harm),
    ]
    obj = cp.sum(cp.square(c_R) + cp.square(c_I))
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    if prob.value is None:
        return float("inf"), prob.status, None
    # Verify on dense cap grid
    c_opt = (c_R.value + 1j * c_I.value) / tau.value
    r_opt = r_tilde.value / tau.value
    err_pts = Phi_pts @ (d_coeff - w_cplx * c_opt)
    max_err = float(np.max(np.abs(err_pts)))
    q_norm2 = float(np.sum(np.abs(c_opt) ** 2))
    df_cert = q_norm2 / ((1.0 - s * (max(max_err, r_opt) + eps_L)) ** 2)
    return df_cert, prob.status, {"r_opt": r_opt, "max_err": max_err, "eps_L": eps_L}

def optimize_physical_array_general(N, theta0_deg, psi_deg, ka, gamma0, mode="open"):
    th0 = math.radians(theta0_deg)
    psi = math.radians(psi_deg)
    u0 = np.array([math.sin(psi), 0.0, math.cos(psi)])
    rng = np.random.default_rng(123)
    def eval_x(x):
        th = np.clip(x[:N], 0.0, th0)
        ph = x[N:]
        pts = np.column_stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
        return -physical_array_df_wng(pts, ka, gamma0, u0=u0, mode=mode)
    cands = []
    # Endfire-friendly line along x-arc of cap (y=0, theta in [-th0, th0])
    th_arc = np.linspace(-th0, th0, N)
    cands.append(np.concatenate([np.abs(th_arc), np.where(th_arc >= 0, 0.0, math.pi)]))
    # Rim + center
    ph_rim = np.linspace(0, 2*math.pi, N, endpoint=False)
    cands.append(np.concatenate([np.full(N, th0), ph_rim]))
    for _ in range(25):
        z_r = rng.uniform(math.cos(th0), 1.0, N)
        cands.append(np.concatenate([np.arccos(z_r), rng.uniform(0, 2*math.pi, N)]))
    scored = sorted([(eval_x(x), x) for x in cands], key=lambda t: t[0])
    best = -scored[0][0]
    for _, x0 in scored[:4]:
        res = opt.minimize(eval_x, x0, method="Powell", options={"maxiter": 400, "ftol": 1e-6})
        if -res.fun > best: best = -res.fun
    return best

if __name__ == "__main__":
    print("=== PRONG B (ENDFIRE BTE HEARING AID psi=90 deg): 2D Spherical-Cap Putinar SOS vs Optimal Physical Array ===")
    print(f"{'Mode':5s} {'th0':>3s} {'psi':>3s} {'ka':>4s} {'N':>2s} {'WNG':>4s} | {'2D SOS(dB)':>10s} {'Phys(dB)':>9s} {'Gap(dB)':>8s} {'Gap%':>6s} | {'Status':>8s} {'Time':>5s}")
    configs = [
        ("open",  30, 90, 1.0, 2, 0.0, 8),
        ("open",  30, 90, 1.0, 4, 0.0, 8),
        ("open",  30, 90, 2.0, 4, 0.0, 8),
        ("open",  60, 90, 1.0, 4, 0.0, 8),
        ("open",  60, 90, 2.0, 8, 3.0, 8),
        ("rigid", 30, 90, 1.0, 2, 0.0, 8),
        ("rigid", 30, 90, 1.0, 4, 0.0, 8),
        ("rigid", 60, 90, 2.0, 8, 3.0, 8),
    ]
    for mode, th0, psi, ka, N, wng_db, L in configs:
        t0 = time.time()
        gamma0 = 10.0 ** (wng_db / 10.0)
        df_sdp, st, info = solve_endfire_cap_sos(th0, psi, ka, N / gamma0, L=L, mode=mode)
        df_phys = optimize_physical_array_general(N, th0, psi, ka, gamma0, mode=mode)
        di_s = 10 * math.log10(df_sdp)
        di_p = 10 * math.log10(max(df_phys, 1e-12))
        gap_db = di_s - di_p
        gap_pct = (df_sdp / max(df_phys, 1e-12) - 1.0) * 100.0
        print(f"{mode:5s} {th0:3d} {psi:3d} {ka:4.1f} {N:2d} {wng_db:4.0f} | {di_s:10.4f} {di_p:9.4f} {gap_db:8.4f} {gap_pct:5.2f}% | {st:>8s} {time.time()-t0:4.1f}s", flush=True)
