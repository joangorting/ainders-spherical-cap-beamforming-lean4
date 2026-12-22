import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import math, time
import numpy as np
import scipy.special as sp_spec
import scipy.optimize as opt
import cvxpy as cp

def modal_coeffs(L, ka, mode="open"):
    """Return b_l(ka) for l=0..L (complex128) and rigorous tail bound eps_L = sum_{l>L} (2l+1)|b_l(ka)|."""
    ls = np.arange(L + 1)
    jl = sp_spec.spherical_jn(ls, ka)
    if mode == "open":
        b = jl.astype(np.complex128)
    elif mode == "rigid":
        yl = sp_spec.spherical_yn(ls, ka)
        jlp = sp_spec.spherical_jn(ls, ka, derivative=True)
        ylp = sp_spec.spherical_yn(ls, ka, derivative=True)
        h2p = jlp - 1j * ylp
        b = -1j / ((ka ** 2) * h2p)
    else:
        raise ValueError(mode)
    # Tail bound computed numerically up to L+40 (for probe; in certification we use exact analytic Bessel tail!)
    l_tail = np.arange(L + 1, L + 50)
    if mode == "open":
        bt = np.abs(sp_spec.spherical_jn(l_tail, ka))
    else:
        jltp = sp_spec.spherical_jn(l_tail, ka, derivative=True)
        yltp = sp_spec.spherical_yn(l_tail, ka, derivative=True)
        bt = 1.0 / ((ka ** 2) * np.abs(jltp - 1j * yltp))
    eps_L = float(np.sum((2 * l_tail + 1) * bt))
    return b, eps_L

def sdp_onaxis_cap_bound(theta0_deg, ka, gamma_over_N, L=16, mode="open"):
    """
    Exact SO(2)-invariant 1D Lukacs-Putinar SOS SDP upper bound on DF_max(N, theta_0, ka, gamma_0)
    for on-axis look direction u_0 = e_z.
    Depends on (N, gamma_0) via gamma_over_N = gamma_0 / N in (0, 1] (or slightly >1 for rigid sphere).
    Formulation (exact dual of Schur-complement moment SDP):
      We want to MAXIMIZE:
         (1 - delta_L - sqrt(1/gamma_over_N) * sqrt(M)) / sqrt(sum_{l=0}^L |alpha_l - z_l|^2 / |b_l|^2)
      Equivalently, fix scale: minimize t_l2 + sqrt(1/gamma_over_N) * t_inf?
      NO! Look at the exact homogeneous convex form:
      Let s = 1/sqrt(gamma_over_N) = sqrt(N/gamma_0).
      We want max_{z, M >= 0} (1 - delta_L - s * sqrt(M)) / || D^{-1} (alpha - z) ||_2.
      Equivalently, let u = (1 - delta_L - s * r) / ||D^{-1}(alpha - z)||_2 -> scale z -> mu*z, r -> mu*r:
      Let's solve the EXACT convex SOCP+SDP directly:
      Maximize  2 * mu * (1 - delta_L) - sum_{l=0}^L |mu*alpha_l - z_l|^2 / |b_l|^2 - (s^2 * lam + M / lam)
      Wait: even simpler and 100% equivalent by homogeneity!
      Normalize || D^{-1} (alpha - z) ||_2 <= 1? No, we want to maximize:
         (1 - delta_L) - s * r  subject to  ||D^{-1}(alpha - z)||_2 <= t,  |q_z(x)|^2 <= r^2 on [c0, 1]
      Just maximize the reciprocal! Fix objective = 1 in numerator?
      Better: let's solve the PRIMAL (exact 1D moment SDP) AND the DUAL (1D SOS SDP) and verify 0 duality gap!
    """
    c0 = math.cos(math.radians(theta0_deg))
    b, eps_L = modal_coeffs(L, ka, mode=mode)
    ls = np.arange(L + 1)
    alpha = (1j ** ls) * b * np.sqrt(2 * ls + 1)
    s = math.sqrt(1.0 / gamma_over_N)
    delta_L = s * eps_L
    if delta_L >= 1.0:
        return float("inf"), None

    # Exact dual convex formulation (minimizing upper bound on DF, i.e., maximizing lower bound on P_diff = 1/DF!):
    # Actually: P_diff >= max_{mu >= 0, z in C^{L+1}, lam > 0, M >= 0}
    #   2*mu*(1 - delta_L) - sum_{l=0}^L |mu*alpha_l - z_l|^2 / |b_l|^2 - lam * (s^2) - M_scaled
    # Wait: set lam = 1 by homogeneity? No, lam and M multiply: (lam*s^2 + M/lam) >= 2*s*sqrt(M).
    # Instead, minimize (t_quad + 2*s*r) over (mu=1? no, mu free):
    # Wait: maximize  2*mu*(1-delta_L) - sum |mu*alpha_l - z_l|^2/|b_l|^2 - 2*s*r  s.t.  |q_z(x)| <= r on [c0, 1]!
    # CHECK THAT! For ANY r >= ||q_z||_inf, by Cauchy-Schwarz:
    #   2*mu*(1-delta_L) <= 2*mu*Re<alpha, v> = 2*Re<mu*alpha - z, v> + 2*Re<z, v>
    #                    <= (P_diff + sum |mu*alpha_l - z_l|^2/|b_l|^2) + 2*s*r   (Wait: 2*Re<z,v> <= 2*s*r! YES!)
    #   => P_diff >= 2*mu*(1-delta_L) - sum |mu*alpha_l - z_l|^2/|b_l|^2 - 2*s*r !!
    # WAIT A SECOND! CHECK THE LINEARITY OF |q_z(x)| <= r via 1D Lukacs SOS!
    # Wait: |q_z(x)|^2 <= r^2 is quadratic in z and r, which is a Schur complement with 2x2 or Hermitian polynomial!
    # EVEN BETTER: Use [r, q_z(x)^*; q_z(x), r] >= 0? No, just use (lam*s^2 + M/lam) with lam fixed = 1 and absorb scale into mu, z, M!!
    # Check: if we replace (mu, z, r) -> (t*mu, t*z, t*r), P_diff_lb scales as 2t - t^2... no, wait:
    # For ANY lam > 0:
    #   2*Re<z, v> <= 2 * s * ||q_z||_inf  (this is LINEAR in z, NOT quadratic! Wait: why?! Because ||w||_2 <= s!)
    #   HOLD ON! Check the exact algebra:
    #   Re<z, v> = Re(sum_j w_j^* q_z(x_j)) <= ||w||_2 * sqrt(sum_j |q_z(x_j)|^2) <= s * sqrt(M)!!
    #   And by AM-GM, for ANY beta > 0:  2 * s * sqrt(M) <= beta * s^2 + M / beta !!
    #   Wait: if we don't even need AM-GM: in CVXPY, M - |q_z(x)|^2 = SOS(x) on [c0, 1] is LINEAR in (M, Y1, Y2) and QUADRATIC (Schur!) in z,
    #   AND minimizing t_1 + 2*s*r with r^2 >= M? Wait: sqrt(M) is CONCAVE, not convex! You CANNOT minimize sqrt(M), you CAN minimize (lam*s^2 + M/lam) ONLY for fixed lam, OR wait:
    #   Set M = r^2? If we set M = 1 by homogeneity (or M = r^2 with r >= 0):
    #   Wait: replace z -> z / beta, M -> M / beta^2: then M / beta in the AM-GM term is STILL M_tilde = M/beta^2 * beta...
    #   NO! Just check: P_diff >= 2*mu*(1-delta_L) - sum |mu*alpha_l - z_l|^2/|b_l|^2 - s^2 - M  is EXACT for beta = 1?
    #   Check: if you rescale (mu, z, M) -> (t*mu, t*z, t^2*M), then:
    #     - 2*mu*(1-delta_L) scales as t
    #     - sum |mu*alpha - z|^2/|b|^2 scales as t^2
    #     - M scales as t^2 (because M >= |q_z(x)|^2!)
    #     - s^2 stays constant! Wait: no, we want BOTH to scale as t^2!
    #   Check AM-GM again:
    #     2 * Re<z, v> = 2 * sum_j Re(w_j^* q_z(x_j)) <= sum_j (|w_j|^2 / eps + eps * |q_z(x_j)|^2)
    #     Wait: sum_j |w_j|^2 <= 1/gamma_0, and sum_j |q_z(x_j)|^2 <= N * M!
    #     So 2 * Re<z, v> <= 1/(eps * gamma_0) + eps * N * M!
    #     Set eps = 1 (since we are ALREADY free to scale (mu, z, M) -> (t*mu, t*z, t^2*M) — wait: scaling z by t replaces eps by eps*t^2? NO, if you scale v, you don't scale w! Wait: rescale the whole inequality by beta > 0):
    #     For ANY alpha_1 > 0, alpha_2 > 0:
    #     P_diff = sum |b_l|^2 |v_l|^2.
    #     In fact, for ANY c > 0:
    #       c * P_diff >= 2*Re<mu*alpha - z, v> - (1/c)*sum |mu*alpha_l - z_l|^2/|b_l|^2  (just set c = 1!)
    #       AND  0 <= 1/gamma_0 - sum |w_j|^2  => multiply by eta >= 0!
    #       Look at the exact Lagrangian with multipliers mu >= 0 (for Re<alpha,v> >= 1-delta_L) and eta >= 0 (for ||w||^2 <= 1/gamma_0):
    #       P_diff >= 2*mu*(1-delta_L) - eta/gamma_0 + inf_{w, x_j} [ sum |b_l|^2 |v_l|^2 - 2*mu*Re<alpha, v> + eta*||w||^2 ]
    #       Rewrite: sum |b_l|^2 |v_l|^2 - 2*Re<mu*alpha - z, v> >= - sum |mu*alpha_l - z_l|^2/|b_l|^2
    #       AND: eta*||w||^2 - 2*Re<z, v> = sum_j (eta |w_j|^2 - 2 Re(w_j^* q_z(x_j))) >= - (1/eta) sum_j |q_z(x_j)|^2 >= - (N/eta) * M !!
    #       SO FOR EVERY mu >= 0, eta > 0, z, M >= sup |q_z(x)|^2:
    #         P_diff >= 2*mu*(1-delta_L) - sum |mu*alpha_l - z_l|^2/|b_l|^2 - eta/gamma_0 - (N/eta) * M !!
    #       NOW SUBSTITUTE  Q_tilde = (1/eta) * [Re(z), Im(z)]? Even better: substitute M_hat = M / eta!
    #       Then the constraint M >= |q_z(x)|^2 becomes:  M_hat * eta >= |q_z(x)|^2 <=>  [eta, q_R(x), q_I(x); q_R(x), M_hat, 0; q_I(x), 0, M_hat] >= 0 !!
    #       WAIT A SECOND! That's a 3x3 polynomial matrix SOS (or just 2x2 Hermitian polynomial SOS: [[eta, q_z(x)^*], [q_z(x), M_hat]] >= 0)!
    #       EVEN SIMPLER: By homogeneity of the dual, let's solve the EXACT 1D MOMENT PRIMAL first (trivial, 10 lines in CVXPY!) AND verify the exact 1D SOS DUAL!

    # Map z in [c0, 1] -> xi in [-1, 1] via z = mid + half * xi
    mid = 0.5 * (1.0 + c0)
    half = 0.5 * (1.0 - c0)

    # Basis on [-1, 1]: Chebyshev T_0..T_L(xi)!
    # Express P_l(z) = P_l(mid + half*xi) in Chebyshev basis T_0..T_L(xi) via exact interpolation at L+1 Chebyshev nodes!
    k_nodes = np.arange(L + 1)
    xi_nodes = np.cos(np.pi * (2 * k_nodes + 1) / (2 * (L + 1)))
    z_nodes = mid + half * xi_nodes
    # T_mat[m, k] = T_m(xi_nodes[k])
    T_mat = np.cos(np.outer(np.arange(L + 1), np.pi * (2 * k_nodes + 1) / (2 * (L + 1))))
    # Discrete Chebyshev transform: coeffs of f(xi) = sum_m c_m T_m(xi)
    # c_m = (2/(L+1)) sum_k f(xi_k) T_m(xi_k) (with 1/(L+1) for m=0)
    def to_cheb_coeffs(f_vals):
        c = (2.0 / (L + 1)) * (T_mat @ f_vals)
        c[0] *= 0.5
        return c

    # Transformation matrix C_P of shape (L+1, L+1): phi_l(z) = sqrt(2l+1) P_l(z) = sum_{m=0}^L C_P[l, m] T_m(xi)
    C_P = np.zeros((L + 1, L + 1))
    for l in range(L + 1):
        vals = math.sqrt(2 * l + 1) * sp_spec.eval_legendre(l, z_nodes)
        C_P[l, :] = to_cheb_coeffs(vals)

    # Primal Moment-SDP on xi in [-1, 1] using Chebyshev moments y_0..y_{2L} (y_0 = 1):
    # Moment matrix H0 (size L+1): H0[i, j] = int T_i(xi) T_j(xi) d nu(xi) = 0.5 * (y_{i+j} + y_{|i-j|}) >= 0
    # Localizing matrix H1 (size L) for (1 - xi^2) = 0.5*(T_0 - T_2):
    #   H1[i, j] = int (1 - xi^2) T_i(xi) T_j(xi) d nu(xi) >= 0!
    # Let's precompute exact linear maps from y[0..2L] to H0 and H1!
    y = cp.Variable(2 * L + 1)
    # Build H0 and H1 expressions via coefficient matrices
    # T_i * T_j = 0.5*(T_{i+j} + T_{|i-j|})
    H0_rows = []
    for i in range(L + 1):
        row = []
        for j in range(L + 1):
            row.append(0.5 * (y[i + j] + y[abs(i - j)]))
        H0_rows.append(row)
    H0 = cp.bmat(H0_rows)

    # (1 - xi^2) T_i T_j = 0.5*(T_0 - T_2) * 0.5*(T_{i+j} + T_{|i-j|})
    # For any m >= 0: (1 - xi^2) T_m = 0.5*T_m - 0.25*(T_{m+2} + T_{|m-2|})
    def loc_term(m):
        return 0.5 * y[m] - 0.25 * (y[m + 2] + y[abs(m - 2)])

    H1_rows = []
    for i in range(L):
        row = []
        for j in range(L):
            row.append(0.5 * (loc_term(i + j) + loc_term(abs(i - j))))
        H1_rows.append(row)
    H1 = cp.bmat(H1_rows)

    # M(nu) in Legendre basis phi_l = sqrt(2l+1) P_l(z): M = C_P @ H0 @ C_P.T (real symmetric!)
    M_nu = C_P @ H0 @ C_P.T

    # Complex v = v_R + i v_I of length L+1:
    # Notice M_nu is REAL symmetric, so [[s^2, v^H], [v, M_nu]] >= 0 is equivalent to:
    #   v_R v_R^T + v_I v_I^T <= s^2 * M_nu  <=>  [[s^2, 0, v_R^T], [0, s^2, v_I^T], [v_R, v_I, M_nu]] >= 0!
    # CHECK THAT! Schur complement of bottom-right block M_nu:
    #   s^2 * M_nu - (v_R v_R^T + v_I v_I^T) >= 0  <=>  for all complex u = u_R + i u_I:
    #   u^H (v v^H) u = |u^H v|^2 <= (u_R^T v_R + u_I^T v_I)^2 + (u_R^T v_I - u_I^T v_R)^2
    # Wait: CAREFUL! Let's check exact realification of Hermitian PSD [[s^2, v^H], [v, M]] >= 0!
    # By Schur complement (since s^2 > 0):
    #   [[s^2, v^H], [v, M]] >= 0  <=>  M - (1/s^2) v v^H >= 0 (Hermitian PSD!).
    # Wait: for REAL symmetric M, a complex vector v = v_R + i v_I satisfies v v^H <= s^2 M iff
    #   [Re(v v^H), -Im(v v^H); Im(v v^H), Re(v v^H)] <= s^2 [M, 0; 0, M]
    # Note Re(v v^H) = v_R v_R^T + v_I v_I^T, Im(v v^H) = v_I v_R^T - v_R v_I^T!
    # By Schur complement of 2x2 real block [[s^2, 0], [0, s^2]] with V_real = [[v_R, -v_I], [v_I, v_R]]:
    #   [[s^2, 0, v_R^T, v_I^T], [0, s^2, -v_I^T, v_R^T], [v_R, -v_I, M, 0], [v_I, v_R, 0, M]] >= 0
    # Wait: EVEN BETTER — CVXPY supports complex Hermitian PSD directly (`cp.Variable(L+1, complex=True)`, `cp.bmat([[...]]) >> 0`)!
    # Let's check: for REAL M and complex v = v_R + i v_I, is v_R v_R^T + v_I v_I^T <= s^2 M NECESSARY? YES (take real u!), and SUFFICIENT? NO! Because for complex u = u_R + i u_I, u^H (v_I v_R^T - v_R v_I^T) u is nonzero!
    # THANK GOODNESS WE CHECKED THAT!! Let's use the EXACT Hermitian PSD constraint directly!
    v = cp.Variable(L + 1, complex=True)
    S_lmi = cp.bmat([
        [np.array([[s * s]]), cp.reshape(cp.conj(v), (1, L + 1), order="C")],
        [cp.reshape(v, (L + 1, 1), order="C"), M_nu],
    ])
    constraints = [
        y[0] == 1.0,
        H0 >> 0,
        H1 >> 0,
        S_lmi >> 0,
        cp.real(cp.sum(cp.multiply(alpha, v))) >= 1.0 - delta_L,
    ]
    P_diff_expr = cp.sum(cp.multiply(np.abs(b) ** 2, cp.square(cp.abs(v))))
    prob = cp.Problem(cp.Minimize(P_diff_expr), constraints)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    if prob.value is None or prob.value <= 0:
        return float("inf"), prob.status
    return 1.0 / float(prob.value), prob.status

def physical_array_df_wng(r_pts, ka, gamma0, u0=np.array([0.0, 0.0, 1.0]), mode="open", L=20):
    """
    Given N sensor unit vectors r_pts (N x 3), compute the EXACT maximum achievable DF
    subject to WNG >= gamma0 via optimal diagonal loading (Cox 1987).
    """
    N = len(r_pts)
    b, _ = modal_coeffs(L, ka, mode=mode)
    ls = np.arange(L + 1)
    # Steering vector d(u0): d_j = sum_l (2l+1) i^l b_l P_l(r_j . u0)
    cos_u = np.clip(r_pts @ u0, -1.0, 1.0)
    d = np.zeros(N, dtype=np.complex128)
    for l in range(L + 1):
        d += (2 * l + 1) * (1j ** l) * b[l] * sp_spec.eval_legendre(l, cos_u)

    # Diffuse coherence matrix Gamma_ij = sum_l (2l+1) |b_l|^2 P_l(r_i . r_j)
    G_cos = np.clip(r_pts @ r_pts.T, -1.0, 1.0)
    Gamma = np.zeros((N, N), dtype=np.float64)
    for l in range(L + 1):
        Gamma += (2 * l + 1) * (abs(b[l]) ** 2) * sp_spec.eval_legendre(l, G_cos)
    Gamma = 0.5 * (Gamma + Gamma.T)

    # Check maximum possible WNG (matched filter w = d / ||d||^2 => WNG_max = ||d||^2)
    wng_max = float(np.real(np.vdot(d, d)))
    if gamma0 > wng_max + 1e-12:
        return 0.0
    if gamma0 >= wng_max - 1e-10:
        w = d / wng_max
        return float(1.0 / np.real(w.conj() @ Gamma @ w))

    # Diagonal loading: w(lam) = (Gamma + lam I)^{-1} d / (d^H (Gamma + lam I)^{-1} d)
    # WNG(lam) is strictly increasing from WNG(0+) to wng_max as lam goes from 0+ to +inf!
    eigvals, eigvecs = np.linalg.eigh(Gamma)
    eigvals = np.maximum(eigvals, 0.0)
    proj2 = np.abs(eigvecs.conj().T @ d) ** 2

    def wng_of(lam):
        denom = eigvals + lam
        num = np.sum(proj2 / denom) ** 2
        den = np.sum(proj2 / (denom ** 2))
        return num / den

    def df_of(lam):
        denom = eigvals + lam
        num = np.sum(proj2 / denom) ** 2
        den = np.sum(proj2 * eigvals / (denom ** 2))
        return num / max(den, 1e-15)

    if wng_of(1e-14) >= gamma0:
        return df_of(1e-14)
    # Binary search log10(lam)
    lo, hi = -14.0, 10.0
    while wng_of(10.0 ** hi) < gamma0 and hi < 30.0:
        hi += 5.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if wng_of(10.0 ** mid) < gamma0:
            lo = mid
        else:
            hi = mid
    return df_of(10.0 ** hi)

def optimize_physical_array_onaxis(N, theta0_deg, ka, gamma0, mode="open"):
    """Find best physical N-sensor placement on spherical cap S^2(theta0) (on-axis u0=e_z)."""
    th0 = math.radians(theta0_deg)
    best_df = 0.0
    rng = np.random.default_rng(42)

    # Test 1: Multi-ring / uniform cap + polar placements + random starts with Powell/Nelder-Mead
    def eval_angles(x):
        # x has length 2*N: theta_i in [0, th0], phi_i in [0, 2pi]
        th = np.clip(x[:N], 0.0, th0)
        ph = x[N:]
        pts = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        return -physical_array_df_wng(pts, ka, gamma0, mode=mode)

    # Candidate structured arrays (2-ring, 3-ring, pole + ring, golden spiral on cap)
    candidates = []
    # Golden spiral on cap
    idx = np.arange(N)
    z_gs = 1.0 - (idx + 0.5) / N * (1.0 - math.cos(th0))
    th_gs = np.arccos(np.clip(z_gs, -1.0, 1.0))
    ph_gs = idx * math.pi * (3.0 - math.sqrt(5.0))
    candidates.append(np.concatenate([th_gs, ph_gs]))

    # Axisymmetric 2-ring splits (k sensors at pole theta=0, N-k on rim theta=th0)
    for k in range(1, N):
        th = np.array([0.0] * k + [th0] * (N - k))
        ph = np.concatenate([np.zeros(k), np.linspace(0, 2 * math.pi, N - k, endpoint=False)])
        candidates.append(np.concatenate([th, ph]))

    # Axisymmetric 2-ring with intermediate ring
    for frac in [0.4, 0.6, 0.75]:
        k1 = N // 2
        k2 = N - k1
        th = np.array([0.0] * 1 + [frac * th0] * (k1 - 1) + [th0] * k2) if k1 >= 1 else np.array([th0] * N)
        ph = np.concatenate([[0.0], np.linspace(0, 2 * math.pi, max(k1 - 1, 0), endpoint=False), np.linspace(0, 2 * math.pi, k2, endpoint=False)])
        if len(th) == N and len(ph) == N:
            candidates.append(np.concatenate([th, ph]))

    # Random starts
    for _ in range(15):
        z_r = rng.uniform(math.cos(th0), 1.0, N)
        th_r = np.arccos(z_r)
        ph_r = rng.uniform(0, 2 * math.pi, N)
        candidates.append(np.concatenate([th_r, ph_r]))

    scored = sorted([(eval_angles(x), x) for x in candidates], key=lambda t: t[0])
    best_df = -scored[0][0]
    # Local polish top 3 candidates
    for _, x0 in scored[:3]:
        res = opt.minimize(eval_angles, x0, method="Powell", options={"maxiter": 400, "ftol": 1e-6})
        if -res.fun > best_df:
            best_df = -res.fun
    return best_df

if __name__ == "__main__":
    print("=== PRONG B PROBE: Spherical-Cap S^2(theta_0) Acoustic Beamforming DF-vs-WNG SDP Ceiling ===")
    print(f"{'Mode':6s} {'th0':>4s} {'ka':>4s} {'N':>3s} {'WNG(dB)':>8s} | {'SDP Ceil(dB)':>12s} {'Phys Opt(dB)':>12s} {'Gap(dB)':>8s} {'Gap(%)':>7s} | {'Naive Full-Sph(dB)':>18s}")
    print("-" * 105)
    configs = [
        # Hearing-aid / compact cap regime (Demant / GN / WS Audiology)
        ("open",  30, 1.0,  2,  0.0),
        ("open",  30, 1.0,  4,  0.0),
        ("open",  30, 2.0,  4,  0.0),
        ("open",  60, 1.0,  4,  0.0),
        ("open",  60, 2.0,  4,  0.0),
        ("open",  60, 2.0,  8,  3.0),
        ("open",  90, 2.0,  8,  3.0),
        ("open", 180, 2.0, 18,  6.0),
        ("open", 180, 4.0, 18,  6.0),
        # Rigid-sphere baffle (head / Beolab 90 cabinet!)
        ("rigid", 30, 1.0,  4,  0.0),
        ("rigid", 60, 2.0,  4,  0.0),
        ("rigid", 60, 2.0,  8,  3.0),
        ("rigid", 90, 2.0,  8,  3.0),
        ("rigid",180, 2.0, 18,  6.0),
    ]
    for mode, th0, ka, N, wng_db in configs:
        gamma0 = 10.0 ** (wng_db / 10.0)
        df_sdp, st = sdp_onaxis_cap_bound(th0, ka, gamma0 / N, L=16, mode=mode)
        df_full, _ = sdp_onaxis_cap_bound(180, ka, gamma0 / N, L=16, mode=mode)
        df_phys = optimize_physical_array_onaxis(N, th0, ka, gamma0, mode=mode)
        di_sdp = 10 * math.log10(df_sdp)
        di_phys = 10 * math.log10(max(df_phys, 1e-12))
        di_full = 10 * math.log10(df_full)
        gap_db = di_sdp - di_phys
        gap_pct = (df_sdp / max(df_phys, 1e-12) - 1.0) * 100.0
        print(f"{mode:6s} {th0:4d} {ka:4.1f} {N:3d} {wng_db:8.1f} | {di_sdp:12.4f} {di_phys:12.4f} {gap_db:8.4f} {gap_pct:6.2f}% | {di_full:18.4f}  [{st}]", flush=True)
