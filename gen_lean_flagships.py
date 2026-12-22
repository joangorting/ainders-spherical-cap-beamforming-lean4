"""
Generate Pure-Kernel End-to-End Lean 4.36.0 Flagship Certificates
(ZERO native_decide, ZERO sorry, STRICTLY {propext, Classical.choice, Quot.sound} axioms!)
directly invoking `Core.dual_kernel_df_ceiling` via `EndToEnd.endToEnd1D_df_ceiling` and
`EndToEnd.endToEnd2D_df_ceiling` using pure-kernel `QInt` arithmetic for 4 Flagship Regimes:
  1. hearing_aid_broadside_30_open    (4-Mic 30 deg Broadside Hearing Aid, Open Sphere)
  2. hearing_aid_broadside_30_rigid   (4-Mic 30 deg Broadside Hearing Aid, Rigid Head Baffle)
  3. sphere18_fullsphere_open         (18-Driver Full-Sphere Loudspeaker Enclosure, ka=2, WNG>=6 dB)
  4. hearing_aid_endfire_bte_30_open  (2-Mic 30 deg Endfire BTE Hearing Aid, c0=433/500)
"""
import os, json, math
from fractions import Fraction
import numpy as np
from certify_exact_q import (
    legendre_coeffs_q, cheb_polys_1d_q, compose_linear_1d_q, exact_even_y_harmonics_q
)
from certify_endfire_2d import add2, sub_z_to_xi_2d
from validated_bessel_iv import validated_modal_enclosures_iv

def frac(p): return Fraction(int(p[0]), int(p[1]))

def poly1_add(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]

def poly1_sub(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)]

def poly1_mul(a, b):
    if not a or not b: return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out

def poly1_scale(c, a):
    return [c * x for x in a]

def compact_iv_enclosures(L, ka_frac, mode, denom=10**12):
    bR_iv, bI_iv, bErr_iv, epsL_iv = validated_modal_enclosures_iv(L, ka_frac, mode=mode)
    bR_c, bI_c, bErr_c = [], [], []
    for l in range(L + 1):
        r_mid = Fraction(int(round(float(bR_iv[l]) * denom)), denom)
        i_mid = Fraction(int(round(float(bI_iv[l]) * denom)), denom)
        rad_exact = bErr_iv[l] + abs(bR_iv[l] - r_mid) + abs(bI_iv[l] - i_mid)
        r_den = 10**15
        rad_up = Fraction(int(rad_exact * r_den) + 1, r_den)
        if rad_up < rad_exact:
            raise RuntimeError("Outward rounding failed")
        bR_c.append(r_mid)
        bI_c.append(i_mid)
        bErr_c.append(rad_up)
    e_den = 10**15
    epsL_up = Fraction(int(epsL_iv * e_den) + 1, e_den)
    if epsL_up < epsL_iv:
        raise RuntimeError("Outward epsL rounding failed")
    return bR_c, bI_c, bErr_c, epsL_up

def fmt_qint(f):
    return f"(⟨{f.numerator}, {f.denominator - 1}⟩ : QInt)"

def fmt_qint_list(name, lst):
    items = ", ".join(f"⟨{f.numerator}, {f.denominator - 1}⟩" for f in lst)
    return f"def {name} : List QInt := [{items}]"

def build_1d_lean_cert(cert_path, lean_name):
    cert = json.load(open(cert_path))
    L = cert["L"]
    c0 = frac(cert["c0"])
    ka_frac = frac(cert["ka"])
    mode = cert["mode"]
    mid = (Fraction(1) + c0) / 2
    half = (Fraction(1) - c0) / 2

    b_R, b_I, b_err, eps_L = compact_iv_enclosures(L, ka_frac, mode)
    c_R = [frac(p) for p in cert["c_R"]]
    c_I = [frac(p) for p in cert["c_I"]]
    r_sos = frac(cert["r_sos"])

    P = legendre_coeffs_q(L)
    eR_z = [Fraction(0)] * (L + 1)
    eI_z = [Fraction(0)] * (L + 1)
    for l in range(L + 1):
        rem = l % 4
        wr, wi = [(b_R[l], b_I[l]), (-b_I[l], b_R[l]), (-b_R[l], -b_I[l]), (b_I[l], -b_R[l])][rem]
        wr *= (2 * l + 1); wi *= (2 * l + 1)
        dr, di = Fraction(1) - c_R[l], -c_I[l]
        ar, ai = wr * dr - wi * di, wr * di + wi * dr
        for k, v in enumerate(P[l]):
            eR_z[k] += ar * v; eI_z[k] += ai * v
    eR_xi = compose_linear_1d_q(eR_z, mid, half)
    eI_xi = compose_linear_1d_q(eI_z, mid, half)

    # Integer SOS factor scales: S_P = 10^7, S_D = 10^8 -> S_TOT = 10^22
    S_P = 10 ** 7
    S_D = 10 ** 8
    S_TOT = S_D * S_P * S_P

    d0, d1 = L // 2, L // 2 - 1
    T0 = [[int(v) for v in p] for p in cheb_polys_1d_q(d0)]
    T1 = [[int(v) for v in p] for p in cheb_polys_1d_q(d1)]

    def eig_factors_1d(G_raw, deg_b, T_polys):
        n = len(G_raw)
        G_flt = np.array([[float(frac(x)) for x in row] for row in G_raw], dtype=np.float64)
        G_flt = 0.5 * (G_flt + G_flt.T)
        w, V = np.linalg.eigh(G_flt)
        if np.min(w) <= 0:
            raise RuntimeError("Non-PD Gram matrix")
        m = deg_b + 1
        factors = []
        for k in range(n):
            D_int = int(round(w[k] * S_D))
            if D_int <= 0: continue
            ps = []
            for blk in range(3):
                poly_f = np.zeros(deg_b + 1)
                for i in range(m):
                    coeff = V[blk * m + i, k]
                    for deg_t, t_c in enumerate(T_polys[i]):
                        poly_f[deg_t] += coeff * t_c
                ps.append([int(round(x * S_P)) for x in poly_f])
            factors.append((D_int, ps[0], ps[1], ps[2]))
        return factors

    fs0 = eig_factors_1d(cert["G0"], d0, T0)
    fs1 = eig_factors_1d(cert["G1"], d1, T1)

    r0_int = int(round(float(r_sos) * S_TOT))
    eR_int = [int(round(float(v) * S_TOT)) for v in eR_xi]
    eI_int = [int(round(float(v) * S_TOT)) for v in eI_xi]
    err_round_exact = (
        sum(abs(eR_xi[k] - Fraction(eR_int[k], S_TOT)) for k in range(len(eR_xi))) +
        sum(abs(eI_xi[k] - Fraction(eI_int[k], S_TOT)) for k in range(len(eI_xi)))
    )
    er_den = 10**15
    err_round_up = Fraction(int(err_round_exact * er_den) + 1, er_den)

    def sum_fs(fs):
        acc = [[], [], [], [], [], []]
        for D, p0, p1, p2 in fs:
            pairs = [(p0,p0),(p1,p1),(p2,p2),(p0,p1),(p0,p2),(p1,p2)]
            for idx, (pa, pb) in enumerate(pairs):
                acc[idx] = poly1_add(acc[idx], poly1_scale(D, poly1_mul(pa, pb)))
        return acc

    A = sum_fs(fs0)
    B = sum_fs(fs1)
    w1 = [1, 0, -1]
    S_p = [poly1_add(A[i], poly1_mul(w1, B[i])) for i in range(6)]
    tgts = [[r0_int], [r0_int], [r0_int], eR_int, eI_int, []]
    l1s = [sum(abs(x) for x in poly1_sub(tgts[i], S_p[i])) for i in range(6)]
    rho_int = max(l1s[0] + l1s[3] + l1s[4], l1s[3] + l1s[1] + l1s[5], l1s[4] + l1s[5] + l1s[2])

    d_coeff = Fraction(0)
    for l in range(L + 1):
        Pl_xi = compose_linear_1d_q(P[l], mid, half)
        M_l = sum(abs(v) for v in Pl_xi)
        d_coeff += (2 * l + 1) * (abs(Fraction(1) - c_R[l]) + abs(c_I[l])) * b_err[l] * M_l

    r_lean = Fraction(r0_int + rho_int, S_TOT)
    R_tot_lean = r_lean + err_round_up + eps_L + d_coeff
    s_ub = frac(cert["s_ub"])
    q_norm2 = sum((2 * l + 1) * (c_R[l] ** 2 + c_I[l] ** 2) for l in range(L + 1))
    bracket = Fraction(1) - s_ub * R_tot_lean
    if bracket <= 0:
        raise RuntimeError(f"Non-positive bracket for {lean_name}")
    df_lean = q_norm2 / (bracket ** 2)
    DF_UB = Fraction(int(math.ceil(float(df_lean) * 10000)), 10000)
    if DF_UB < df_lean:
        DF_UB += Fraction(1, 10000)

    print(
        f"[Lean 1D E2E] {lean_name:32s} | rho={float(Fraction(rho_int,S_TOT)):.2e} | "
        f"d_coeff={float(d_coeff):.2e} | DF_lean<={math.ceil(float(df_lean)*100000)/100000:.5f} <= {DF_UB} "
        f"({math.ceil(10*math.log10(float(DF_UB))*10000)/10000:.4f} dB)",
        flush=True
    )
    return {
        "kind": "1d", "lean_name": lean_name, "source_json": os.path.basename(cert_path),
        "mode": mode, "ka": ka_frac, "L": L, "c0": c0, "N": cert["N"], "gamma0": frac(cert["gamma0"]),
        "s_ub": s_ub, "epsL": eps_L, "err_round": err_round_up, "bR": b_R, "bI": b_I, "bErr": b_err,
        "cR": c_R, "cI": c_I, "scale": S_TOT, "r0_int": r0_int, "rho_int": rho_int,
        "eR_int": eR_int, "eI_int": eI_int, "fs0": fs0, "fs1": fs1,
        "q_norm2": q_norm2, "r_lean": r_lean, "R_tot": R_tot_lean, "DF_UB": DF_UB,
    }

def build_2d_lean_cert(cert_path, lean_name):
    cert = json.load(open(cert_path))
    L = cert["L"]
    c0 = frac(cert["c0"])          # 433/500 = 866/1000
    ka_frac = frac(cert["ka"])
    mode = cert["mode"]
    mid = (Fraction(1) + c0) / 2   # 933/1000
    half = (Fraction(1) - c0) / 2  # 67/1000
    sx_old = frac(cert["sx"])      # 1/2
    sx = Fraction(501, 1000)       # 1 - c0^2 = 250044/10^6 <= 251001/10^6 = sx^2
    alpha_x = sx / sx_old          # 501/500

    b_R, b_I, b_err, eps_L = compact_iv_enclosures(L, ka_frac, mode)
    c_R = [frac(p) for p in cert["c_R"]]
    c_I = [frac(p) for p in cert["c_I"]]
    r_sos = frac(cert["r_sos"])

    lm_list, U_polys_xz, nu_list, _, _ = exact_even_y_harmonics_q(L)
    U_u0 = [sum(v * (Fraction(1) ** a) * (Fraction(0) ** c) for (a, c), v in U.items()) for U in U_polys_xz]

    def to_new_tx_xi(poly_xz):
        p_xxi = sub_z_to_xi_2d(poly_xz, mid, half, L)
        return {(a, c): v * (sx ** a) for (a, c), v in p_xxi.items() if v != 0}

    U_new = [to_new_tx_xi(U) for U in U_polys_xz]
    eR_2d, eI_2d = {}, {}
    for idx, (l, m) in enumerate(lm_list):
        rem = l % 4
        br, bi = [(b_R[l], b_I[l]), (-b_I[l], b_R[l]), (-b_R[l], -b_I[l]), (b_I[l], -b_R[l])][rem]
        dr, di = U_u0[idx] - c_R[idx], -c_I[idx]
        inv_nu = Fraction(1) / nu_list[idx]
        eR_2d = add2(eR_2d, U_new[idx], (br * dr - bi * di) * inv_nu)
        eI_2d = add2(eI_2d, U_new[idx], (br * di + bi * dr) * inv_nu)

    W1_MULT = 10 ** 6
    w1_poly_int = [[129511, -125022, -4489], [], [-251001]]
    w1_check = to_new_tx_xi({(0, 0): Fraction(1), (2, 0): Fraction(-1), (0, 2): Fraction(-1)})
    if (w1_check[(0, 0)] * W1_MULT != 129511 or w1_check[(0, 1)] * W1_MULT != -125022 or
        w1_check[(0, 2)] * W1_MULT != -4489 or w1_check[(2, 0)] * W1_MULT != -251001):
        raise RuntimeError("w1_poly_int mismatch")

    # Integer SOS factor scales: S_P = 10^7, S_D = 10^12 -> S_TOT = 10^26
    S_P = 10 ** 7
    S_D = 10 ** 12
    S_TOT = S_D * S_P * S_P

    def dict_to_poly2_int(d, scale):
        max_a = max((a for (a, c) in d), default=0)
        out = []
        for a in range(max_a + 1):
            max_c = max((c for (aa, c) in d if aa == a), default=-1)
            row = [int(round(float(d.get((a, c), Fraction(0))) * scale)) for c in range(max_c + 1)]
            out.append(row)
        return out

    degs = [L // 2, (L - 2) // 2, (L - 1) // 2, (L - 3) // 2]
    div_w = [1.0, float(W1_MULT), 1.0, float(W1_MULT)]
    fs_all = []
    for k_w in range(4):
        dk = degs[k_w]
        ex_k = [(a, c) for d in range(dk + 1) for a in range(d + 1) for c in [d - a]]
        mk = len(ex_k)
        G_raw = cert["G_blocks"][k_w]
        G_flt = np.array([[float(frac(x)) for x in row] for row in G_raw], dtype=np.float64)
        G_flt = 0.5 * (G_flt + G_flt.T) / div_w[k_w]
        scales_1 = np.array([float(alpha_x) ** a for (a, c) in ex_k])
        scales_3 = np.concatenate([scales_1, scales_1, scales_1])
        G_flt = (scales_3[:, None] * G_flt) * scales_3[None, :]
        w, V = np.linalg.eigh(G_flt)
        if np.min(w) <= 0:
            raise RuntimeError(f"Non-PD 2D Gram block {k_w}")
        factors = []
        for k in range(3 * mk):
            D_int = int(round(w[k] * S_D))
            if D_int <= 0: continue
            ps = []
            for blk in range(3):
                pdict = {}
                for i, (a, c) in enumerate(ex_k):
                    v_i = int(round(V[blk * mk + i, k] * S_P))
                    if v_i != 0: pdict[(a, c)] = v_i
                max_a = max((a for (a, c) in pdict), default=-1)
                rows = []
                for a in range(max_a + 1):
                    max_c = max((c for (aa, c) in pdict if aa == a), default=-1)
                    rows.append([pdict.get((a, c), 0) for c in range(max_c + 1)])
                ps.append(rows)
            factors.append((D_int, ps[0], ps[1], ps[2]))
        fs_all.append(factors)

    r0_int = int(round(float(r_sos) * S_TOT))
    eR_int = dict_to_poly2_int(eR_2d, S_TOT)
    eI_int = dict_to_poly2_int(eI_2d, S_TOT)

    def poly2_int_to_dict(p):
        d = {}
        for a, row in enumerate(p):
            for c, v in enumerate(row):
                if v != 0: d[(a, c)] = v
        return d

    def mul2_int(A, B):
        out = {}
        for (a1, c1), v1 in A.items():
            for (a2, c2), v2 in B.items():
                k = (a1 + a2, c1 + c2)
                out[k] = out.get(k, 0) + v1 * v2
        return {k: v for k, v in out.items() if v != 0}

    def add2_int(A, B, sc=1):
        out = dict(A)
        for k, v in B.items():
            out[k] = out.get(k, 0) + sc * v
        return {k: v for k, v in out.items() if v != 0}

    def sum_fs2(fs):
        acc = [{}, {}, {}, {}, {}, {}]
        for D, p0, p1, p2 in fs:
            ds = [poly2_int_to_dict(p0), poly2_int_to_dict(p1), poly2_int_to_dict(p2)]
            pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
            for idx, (i, j) in enumerate(pairs):
                acc[idx] = add2_int(acc[idx], mul2_int(ds[i], ds[j]), D)
        return acc

    W_dicts = [
        {(0, 0): 1},
        poly2_int_to_dict(w1_poly_int),
        {(0, 0): 1, (0, 1): 1},
        mul2_int({(0, 0): 1, (0, 1): 1}, poly2_int_to_dict(w1_poly_int)),
    ]
    S_p = [{}, {}, {}, {}, {}, {}]
    for kw in range(4):
        F = sum_fs2(fs_all[kw])
        for idx in range(6):
            S_p[idx] = add2_int(S_p[idx], mul2_int(W_dicts[kw], F[idx]))

    tgts = [{(0, 0): r0_int}, {(0, 0): r0_int}, {(0, 0): r0_int},
            poly2_int_to_dict(eR_int), poly2_int_to_dict(eI_int), {}]
    l1s = [sum(abs(v) for v in add2_int(tgts[i], S_p[i], -1).values()) for i in range(6)]
    rho_int = max(l1s[0] + l1s[3] + l1s[4], l1s[3] + l1s[1] + l1s[5], l1s[4] + l1s[5] + l1s[2])

    err_round_exact = Fraction(0)
    for d_ex, d_int in [(eR_2d, poly2_int_to_dict(eR_int)), (eI_2d, poly2_int_to_dict(eI_int))]:
        for k in set(d_ex.keys()) | set(d_int.keys()):
            err_round_exact += abs(d_ex.get(k, Fraction(0)) - Fraction(d_int.get(k, 0), S_TOT))
    er_den = 10**15
    err_round_up = Fraction(int(err_round_exact * er_den) + 1, er_den)

    d_coeff = Fraction(0)
    for idx, (l, m) in enumerate(lm_list):
        M_lm = sum(abs(v) for v in U_new[idx].values())
        d_coeff += ((abs(U_u0[idx] - c_R[idx]) + abs(c_I[idx])) / nu_list[idx]) * b_err[l] * M_lm

    r_lean = Fraction(r0_int + rho_int, S_TOT)
    R_tot_lean = r_lean + err_round_up + eps_L + d_coeff
    s_ub = frac(cert["s_ub"])
    q_norm2 = sum((c_R[idx] ** 2 + c_I[idx] ** 2) / nu_list[idx] for idx in range(len(lm_list)))
    bracket = Fraction(1) - s_ub * R_tot_lean
    if bracket <= 0:
        raise RuntimeError(f"Non-positive bracket for {lean_name}")
    df_lean = q_norm2 / (bracket ** 2)
    DF_UB = Fraction(int(math.ceil(float(df_lean) * 10000)), 10000)
    if DF_UB < df_lean:
        DF_UB += Fraction(1, 10000)

    print(
        f"[Lean 2D E2E] {lean_name:32s} | rho={float(Fraction(rho_int,S_TOT)):.2e} | "
        f"d_coeff={float(d_coeff):.2e} | DF_lean<={math.ceil(float(df_lean)*100000)/100000:.5f} <= {DF_UB} "
        f"({math.ceil(10*math.log10(float(DF_UB))*10000)/10000:.4f} dB)",
        flush=True
    )
    return {
        "kind": "2d", "lean_name": lean_name, "source_json": os.path.basename(cert_path),
        "mode": mode, "ka": ka_frac, "L": L, "c0": c0, "sx": sx, "N": cert["N"], "gamma0": frac(cert["gamma0"]),
        "s_ub": s_ub, "epsL": eps_L, "err_round": err_round_up, "bR": b_R, "bI": b_I, "bErr": b_err,
        "cR": c_R, "cI": c_I, "scale": S_TOT, "r0_int": r0_int, "rho_int": rho_int,
        "w1_poly": w1_poly_int, "eR_int": eR_int, "eI_int": eI_int,
        "fs0": fs_all[0], "fs1": fs_all[1], "fs2": fs_all[2], "fs3": fs_all[3],
        "q_norm2": q_norm2, "r_lean": r_lean, "R_tot": R_tot_lean, "DF_UB": DF_UB,
    }

def fmt_list_int(lst): return "[" + ", ".join(str(x) for x in lst) + "]"
def fmt_poly2(p): return "[" + ", ".join(fmt_list_int(r) for r in p) + "]"

def fmt_factors1d(fs):
    return "[\n" + ",\n".join(
        f"    ⟨{D}, {fmt_list_int(p0)}, {fmt_list_int(p1)}, {fmt_list_int(p2)}⟩"
        for D, p0, p1, p2 in fs
    ) + "\n  ]"

def fmt_factors2d(fs):
    return "[\n" + ",\n".join(
        f"    ⟨{D}, {fmt_poly2(p0)}, {fmt_poly2(p1)}, {fmt_poly2(p2)}⟩"
        for D, p0, p1, p2 in fs
    ) + "\n  ]"

if __name__ == "__main__":
    c1 = build_1d_lean_cert("certs_exact_q/open_30_ka1_N4_g1.json", "hearing_aid_broadside_30_open")
    c2 = build_1d_lean_cert("certs_exact_q/rigid_30_ka1_N4_g1.json", "hearing_aid_broadside_30_rigid")
    c3 = build_1d_lean_cert("certs_exact_q/open_180_ka2_N18_g4.json", "sphere18_fullsphere_open")
    c4 = build_2d_lean_cert("certs_exact_q/lean_end_open_30_ka1_N2_g1.json", "hearing_aid_endfire_bte_30_open")

    lines = []
    lines.append("module")
    lines.append("")
    lines.append("public import SphericalCapBeamforming.EndToEnd")
    lines.append("")
    lines.append("set_option maxHeartbeats 16000000")
    lines.append("set_option maxRecDepth 50000")
    lines.append("")
    lines.append("@[expose] public section")
    lines.append("")
    lines.append("namespace SphericalCapBeamforming")
    lines.append("")
    lines.append("open scoped BigOperators ComplexConjugate")
    lines.append("")
    lines.append("/-!")
    lines.append("# Pure-Kernel End-to-End Flagship Certificates (Acoustic Beamforming Regimes)")
    lines.append("")
    lines.append("Every theorem below invokes `Core.dual_kernel_df_ceiling` directly via `endToEnd1D_df_ceiling`")
    lines.append("or `endToEnd2D_df_ceiling` and is verified solely by Lean's kernel (`by decide`, zero")
    lines.append("`native_decide`, zero `sorry`, strictly `{propext, Classical.choice, Quot.sound}`).")
    lines.append("Modal enclosures `(bR, bI, bErr)` and tail bounds `epsL` are strictly outward-rounded from")
    lines.append("80-digit `mpmath.iv` Bessel/Hankel enclosures and cross-checked by `verify_lean_provenance.py`.")
    lines.append("-/")
    lines.append("")

    for c in [c1, c2, c3]:
        nm = c["lean_name"]
        lines.append(f"/-! ## Flagship 1D End-to-End Certificate: `{nm}` (DF ≤ {c['DF_UB']} = {math.ceil(10*math.log10(float(c['DF_UB']))*10000)/10000:.4f} dB) -/")
        lines.append(fmt_qint_list(f"bR_{nm}", c["bR"]))
        lines.append(fmt_qint_list(f"bI_{nm}", c["bI"]))
        lines.append(fmt_qint_list(f"bErr_{nm}", c["bErr"]))
        lines.append(fmt_qint_list(f"cR_{nm}", c["cR"]))
        lines.append(fmt_qint_list(f"cI_{nm}", c["cI"]))
        lines.append(f"def cert_{nm} : LukacsCert1D :=")
        lines.append(f"  {{ scale := {c['scale']},")
        lines.append(f"    r0_int := {c['r0_int']},")
        lines.append(f"    rho_int := {c['rho_int']},")
        lines.append(f"    eR_int := {fmt_list_int(c['eR_int'])},")
        lines.append(f"    eI_int := {fmt_list_int(c['eI_int'])},")
        lines.append(f"    fs0 := {fmt_factors1d(c['fs0'])},")
        lines.append(f"    fs1 := {fmt_factors1d(c['fs1'])} }}")
        lines.append("")
        lines.append(f"theorem e2e_check_{nm} :")
        lines.append(f"    checkEndToEnd1D {c['L']} {c['N']} {fmt_qint(c['c0'])} {fmt_qint(c['gamma0'])} "
                     f"{fmt_qint(c['s_ub'])} {fmt_qint(c['epsL'])} {fmt_qint(c['err_round'])} {fmt_qint(c['DF_UB'])} "
                     f"bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} = true := by decide")
        lines.append("")
        lines.append(f"theorem flagship_df_ceiling_{nm}")
        lines.append(f"    (r_z : Fin {c['N']} → ℝ)")
        lines.append(f"    (h_cap : ∀ j : Fin {c['N']}, {fmt_qint(c['c0'])}.toReal ≤ r_z j ∧ r_z j ≤ 1)")
        lines.append(f"    (w d : Fin {c['N']} → ℂ)")
        lines.append(f"    (b_true : Fin {c['L'] + 1} → ℂ)")
        lines.append(f"    (h_b_enc : ∀ l : Fin {c['L'] + 1},")
        lines.append(f"      ‖b_true l - (((getQ bR_{nm} l).toReal : ℂ) + ((getQ bI_{nm} l).toReal : ℂ) * Complex.I)‖ ≤ (getQ bErr_{nm} l).toReal)")
        lines.append(f"    (h_tail : ∀ j : Fin {c['N']},")
        lines.append(f"      ‖d j - ∑ l : Fin {c['L'] + 1}, ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *")
        lines.append(f"        b_true l * (legendreP (l : ℕ) (r_z j) : ℂ)‖ ≤ {fmt_qint(c['epsL'])}.toReal)")
        lines.append(f"    (h_dist : ∑ j : Fin {c['N']}, conj (w j) * d j = 1)")
        lines.append(f"    (h_wng : ∑ j : Fin {c['N']}, ‖w j‖ ^ 2 ≤ 1 / {fmt_qint(c['gamma0'])}.toReal)")
        lines.append(f"    (P_diff : ℝ)")
        lines.append(f"    (h_parseval :")
        lines.append(f"      ∑ l : Fin {c['L'] + 1}, (1 / (2 * (l : ℕ) + 1 : ℝ)) * ‖Complex.I ^ (l : ℕ) * b_true l‖ ^ 2 *")
        lines.append(f"        ‖∑ j : Fin {c['N']}, conj (w j) *")
        lines.append(f"          ((legendreP (l : ℕ) (r_z j) / (1 / (2 * (l : ℕ) + 1 : ℝ)) : ℝ) : ℂ)‖ ^ 2 ≤ P_diff) :")
        lines.append(f"    1 / P_diff ≤ {fmt_qint(c['DF_UB'])}.toReal :=")
        lines.append(f"  endToEnd1D_df_ceiling {c['L']} {c['N']} {fmt_qint(c['c0'])} {fmt_qint(c['gamma0'])} "
                     f"{fmt_qint(c['s_ub'])} {fmt_qint(c['epsL'])} {fmt_qint(c['err_round'])} {fmt_qint(c['DF_UB'])}")
        lines.append(f"    bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} e2e_check_{nm}")
        lines.append(f"    r_z h_cap w d b_true h_b_enc h_tail h_dist h_wng P_diff h_parseval")
        lines.append("")

    nm = c4["lean_name"]
    lines.append(f"/-! ## Flagship 2D End-to-End Certificate: `{nm}` (DF ≤ {c4['DF_UB']} = {math.ceil(10*math.log10(float(c4['DF_UB']))*10000)/10000:.4f} dB) -/")
    lines.append(fmt_qint_list(f"bR_{nm}", c4["bR"]))
    lines.append(fmt_qint_list(f"bI_{nm}", c4["bI"]))
    lines.append(fmt_qint_list(f"bErr_{nm}", c4["bErr"]))
    lines.append(fmt_qint_list(f"cR_{nm}", c4["cR"]))
    lines.append(fmt_qint_list(f"cI_{nm}", c4["cI"]))
    lines.append(f"def cert_{nm} : PutinarCert2D :=")
    lines.append(f"  {{ scale := {c4['scale']},")
    lines.append(f"    r0_int := {c4['r0_int']},")
    lines.append(f"    rho_int := {c4['rho_int']},")
    lines.append(f"    w1_poly := {fmt_poly2(c4['w1_poly'])},")
    lines.append(f"    eR_int := {fmt_poly2(c4['eR_int'])},")
    lines.append(f"    eI_int := {fmt_poly2(c4['eI_int'])},")
    lines.append(f"    fs0 := {fmt_factors2d(c4['fs0'])},")
    lines.append(f"    fs1 := {fmt_factors2d(c4['fs1'])},")
    lines.append(f"    fs2 := {fmt_factors2d(c4['fs2'])},")
    lines.append(f"    fs3 := {fmt_factors2d(c4['fs3'])} }}")
    lines.append("")
    lines.append(f"theorem e2e_check_{nm} :")
    lines.append(f"    checkEndToEnd2D {c4['L']} {c4['N']} {fmt_qint(c4['c0'])} {fmt_qint(c4['sx'])} {fmt_qint(c4['gamma0'])} "
                 f"{fmt_qint(c4['s_ub'])} {fmt_qint(c4['epsL'])} {fmt_qint(c4['err_round'])} {fmt_qint(c4['DF_UB'])} "
                 f"bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} = true := by decide")
    lines.append("")
    lines.append(f"lemma hw1_nonneg_{nm} (x y z : ℝ) (hsph : x ^ 2 + y ^ 2 + z ^ 2 = 1) (_hcap : {fmt_qint(c4['c0'])}.toReal ≤ z) :")
    lines.append(f"    0 ≤ evalPoly2 cert_{nm}.w1_poly (x / {fmt_qint(c4['sx'])}.toReal) ((2 * z - (1 + {fmt_qint(c4['c0'])}.toReal)) / (1 - {fmt_qint(c4['c0'])}.toReal)) := by")
    lines.append(f"  have hwid : evalPoly2 cert_{nm}.w1_poly (x / {fmt_qint(c4['sx'])}.toReal) ((2 * z - (1 + {fmt_qint(c4['c0'])}.toReal)) / (1 - {fmt_qint(c4['c0'])}.toReal)) = 1000000 * y ^ 2 := by")
    lines.append(f"    simp only [cert_{nm}, evalPoly2, evalPoly1, QInt.toReal]")
    lines.append(f"    have hy : y ^ 2 = 1 - x ^ 2 - z ^ 2 := by linarith")
    lines.append(f"    rw [hy]; push_cast; ring")
    lines.append(f"  rw [hwid]; positivity")
    lines.append("")
    lines.append(f"theorem flagship_df_ceiling_{nm}")
    lines.append(f"    (r : Fin {c4['N']} → ℝ × ℝ × ℝ)")
    lines.append(f"    (h_sph : ∀ j : Fin {c4['N']}, (r j).1 ^ 2 + (r j).2.1 ^ 2 + (r j).2.2 ^ 2 = 1)")
    lines.append(f"    (h_cap : ∀ j : Fin {c4['N']}, {fmt_qint(c4['c0'])}.toReal ≤ (r j).2.2)")
    lines.append(f"    (w d : Fin {c4['N']} → ℂ)")
    lines.append(f"    (b_true : Fin {c4['L'] + 1} → ℂ)")
    lines.append(f"    (h_b_enc : ∀ l : Fin {c4['L'] + 1},")
    lines.append(f"      ‖b_true l - (((getQ bR_{nm} l).toReal : ℂ) + ((getQ bI_{nm} l).toReal : ℂ) * Complex.I)‖ ≤ (getQ bErr_{nm} l).toReal)")
    lines.append(f"    (h_tail : ∀ j : Fin {c4['N']},")
    lines.append(f"      ‖d j - ∑ l : Fin {c4['L'] + 1}, ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *")
    lines.append(f"        b_true l * (legendreP (l : ℕ) (r j).1 : ℂ)‖ ≤ {fmt_qint(c4['epsL'])}.toReal)")
    lines.append(f"    (h_dist : ∑ j : Fin {c4['N']}, conj (w j) * d j = 1)")
    lines.append(f"    (h_wng : ∑ j : Fin {c4['N']}, ‖w j‖ ^ 2 ≤ 1 / {fmt_qint(c4['gamma0'])}.toReal)")
    lines.append(f"    (P_diff : ℝ)")
    lines.append(f"    (h_parseval :")
    lines.append(f"      (∑ idx : Fin (evenModesList {c4['L']}).length,")
    lines.append(f"        (harmonicNuQ ((evenModesList {c4['L']})[idx]).1 ((evenModesList {c4['L']})[idx]).2).toReal *")
    lines.append(f"          ‖Complex.I ^ ((evenModesList {c4['L']})[idx]).1 *")
    lines.append(f"            b_true ⟨((evenModesList {c4['L']})[idx]).1, evenModesList_fst_lt {c4['L']} idx⟩‖ ^ 2 *")
    lines.append(f"          ‖∑ j : Fin {c4['N']}, conj (w j) *")
    lines.append(f"            ((evalPoly2Q (harmonicPoly2Q ((evenModesList {c4['L']})[idx]).1 ((evenModesList {c4['L']})[idx]).2) (r j).1 (r j).2.2 /")
    lines.append(f"              (harmonicNuQ ((evenModesList {c4['L']})[idx]).1 ((evenModesList {c4['L']})[idx]).2).toReal : ℝ) : ℂ)‖ ^ 2) ≤ P_diff) :")
    lines.append(f"    1 / P_diff ≤ {fmt_qint(c4['DF_UB'])}.toReal :=")
    lines.append(f"  endToEnd2D_df_ceiling {c4['L']} {c4['N']} {fmt_qint(c4['c0'])} {fmt_qint(c4['sx'])} {fmt_qint(c4['gamma0'])} "
                 f"{fmt_qint(c4['s_ub'])} {fmt_qint(c4['epsL'])} {fmt_qint(c4['err_round'])} {fmt_qint(c4['DF_UB'])}")
    lines.append(f"    bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} e2e_check_{nm} hw1_nonneg_{nm}")
    lines.append(f"    r h_sph h_cap w d b_true h_b_enc h_tail h_dist h_wng P_diff h_parseval")
    lines.append("")
    lines.append("end SphericalCapBeamforming")
    lines.append("")
    lines.append("end")

    out_path = "lean/SphericalCapBeamforming/FlagshipCerts.lean"
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    root_path = "lean/SphericalCapBeamforming.lean"
    with open(root_path, "w") as f:
        f.write("""module

public import SphericalCapBeamforming.Core
public import SphericalCapBeamforming.KernelVerifier
public import SphericalCapBeamforming.PolyKernel
public import SphericalCapBeamforming.QInt
public import SphericalCapBeamforming.EndToEnd
public import SphericalCapBeamforming.FlagshipCerts
""")

    audit_path = "lean/AxiomAudit.lean"
    with open(audit_path, "w") as f:
        f.write("""import SphericalCapBeamforming

#print axioms SphericalCapBeamforming.dual_kernel_df_ceiling
#print axioms SphericalCapBeamforming.matrix_lukacs_sound
#print axioms SphericalCapBeamforming.matrix_putinar_cap_sound
#print axioms SphericalCapBeamforming.rayleigh_term_ratio_le
#print axioms SphericalCapBeamforming.rayleigh_sum_ratio_le
#print axioms SphericalCapBeamforming.checkLukacsCert1D_sound
#print axioms SphericalCapBeamforming.checkPutinarCert2D_sound
#print axioms SphericalCapBeamforming.endToEnd1D_df_ceiling
#print axioms SphericalCapBeamforming.endToEnd2D_df_ceiling
#print axioms SphericalCapBeamforming.flagship_df_ceiling_hearing_aid_broadside_30_open
#print axioms SphericalCapBeamforming.flagship_df_ceiling_hearing_aid_broadside_30_rigid
#print axioms SphericalCapBeamforming.flagship_df_ceiling_sphere18_fullsphere_open
#print axioms SphericalCapBeamforming.flagship_df_ceiling_hearing_aid_endfire_bte_30_open
""")

    lean_meta = []
    for c in [c1, c2, c3, c4]:
        lean_meta.append({
            "lean_name": c["lean_name"], "source_json": c["source_json"],
            "kind": c["kind"], "mode": c["mode"],
            "ka": [c["ka"].numerator, c["ka"].denominator],
            "L": c["L"], "N": c["N"],
            "gamma0": [c["gamma0"].numerator, c["gamma0"].denominator],
            "c0": [c["c0"].numerator, c["c0"].denominator],
            "r_lean": float(c["r_lean"]), "rho": float(Fraction(c["rho_int"], c["scale"])),
            "DF_UB": [c["DF_UB"].numerator, c["DF_UB"].denominator],
            "DF_UB_flt": float(c["DF_UB"]),
            "DI_UB_db": 10.0 * math.log10(float(c["DF_UB"])),
        })
    json.dump(lean_meta, open("certs_exact_q/lean_flagships.json", "w"), indent=2)
    print("Wrote QInt end-to-end FlagshipCerts.lean OK!", flush=True)
