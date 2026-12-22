import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json, math
from fractions import Fraction
import numpy as np
import scipy.optimize as opt
from probe_cap_beamforming import physical_array_df_wng, sdp_onaxis_cap_bound

def generate_tammes_18_packing():
    best_min_ang = 0.0
    best_pts = None
    rng = np.random.default_rng(18)
    for trial in range(12):
        idx = np.arange(18)
        z0 = 1.0 - 2.0 * (idx + 0.5) / 18.0
        r0 = np.sqrt(1.0 - z0 * z0)
        ph0 = idx * math.pi * (3.0 - math.sqrt(5.0))
        P = np.column_stack([r0 * np.cos(ph0), r0 * np.sin(ph0), z0])
        if trial > 0:
            P += 0.25 * rng.standard_normal(P.shape)
            P /= np.linalg.norm(P, axis=1, keepdims=True)
        for beta in [10.0, 30.0, 80.0, 200.0]:
            def obj_grad(x):
                X = x.reshape(18, 3)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                U = X / norms
                G = U @ U.T
                np.fill_diagonal(G, -2.0)
                m = np.max(G)
                E = np.exp(beta * (G - m))
                np.fill_diagonal(E, 0.0)
                Z = np.sum(E)
                val = math.log(0.5 * Z) / beta + m
                gU = 2.0 * (E @ U) / Z
                proj = gU - np.sum(gU * U, axis=1, keepdims=True) * U
                return val, (proj / norms).ravel()
            res = opt.minimize(obj_grad, P.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 400})
            P = res.x.reshape(18, 3)
            P /= np.linalg.norm(P, axis=1, keepdims=True)
        G = P @ P.T
        np.fill_diagonal(G, -2.0)
        ang = math.degrees(math.acos(min(1.0, float(np.max(G)))))
        if ang > best_min_ang:
            best_min_ang = ang
            best_pts = P.copy()
    return best_pts, best_min_ang

def optimize_physical(N, th0_deg, psi_deg, ka, gamma0, mode):
    th0 = math.radians(th0_deg)
    psi = math.radians(psi_deg)
    u0 = np.array([math.sin(psi), 0.0, math.cos(psi)])
    rng = np.random.default_rng(1000 + N + th0_deg + psi_deg)

    def eval_x(x):
        th = np.clip(x[:N], 0.0, th0)
        ph = x[N:]
        pts = np.column_stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
        return -physical_array_df_wng(pts, ka, gamma0, u0=u0, mode=mode, L=22)

    cands = []
    idx = np.arange(N)
    z_gs = 1.0 - (idx + 0.5) / N * (1.0 - math.cos(th0))
    cands.append(np.concatenate([np.arccos(np.clip(z_gs, -1, 1)), idx * math.pi * (3 - math.sqrt(5))]))
    th_arc = np.linspace(-th0, th0, N)
    cands.append(np.concatenate([np.abs(th_arc), np.where(th_arc >= 0, 0.0, math.pi)]))
    for k in range(1, N):
        th = np.array([0.0]*k + [th0]*(N-k))
        ph = np.concatenate([np.zeros(k), np.linspace(0, 2*math.pi, N-k, endpoint=False)])
        cands.append(np.concatenate([th, ph]))
    cands.append(np.concatenate([np.full(N, th0), np.linspace(0, 2*math.pi, N, endpoint=False)]))
    if N % 2 == 0:
        cands.append(np.concatenate([np.full(N, th0), np.array([0.0]*(N//2) + [math.pi]*(N//2))]))
    for _ in range(30):
        z_r = rng.uniform(math.cos(th0), 1.0, N)
        cands.append(np.concatenate([np.arccos(z_r), rng.uniform(0, 2*math.pi, N)]))

    scored = sorted([(eval_x(x), x) for x in cands], key=lambda t: t[0])
    best_val = -scored[0][0]
    best_x = scored[0][1]
    for _, x0 in scored[:5]:
        res = opt.minimize(eval_x, x0, method="Powell", options={"maxiter": 600, "ftol": 1e-7})
        if -res.fun > best_val:
            best_val = -res.fun
            best_x = res.x
    return best_val, best_x

if __name__ == "__main__":
    tammes18, t18_ang = generate_tammes_18_packing()
    print(f"Generated 18-point Tammes sphere packing: min separation = {t18_ang:.4f} deg (Tarnai-Gaspar = 49.5567 deg)", flush=True)

    summary = json.load(open("certs_exact_q/summary.json"))
    rows = []
    print(f"{'Name':24s} | {'Exact-Q(dB)':>11s} {'PhysOpt(dB)':>11s} {'Gap(dB)':>8s} {'Gap%':>6s} | {'FullSph(dB)':>11s} {'Tammes18(dB)':>14s}", flush=True)
    print("-" * 104, flush=True)
    for item in summary:
        name = item["name"]
        mode = item["mode"]
        th0 = item["theta0_deg"]
        psi = item["psi_deg"]
        ka = float(Fraction(*item["ka"]))
        N = item["N"]
        g0 = float(Fraction(*item["gamma0"]))
        df_cert = float(Fraction(*item["df_cert"]))
        di_cert = 10.0 * math.log10(df_cert)

        df_phys, _ = optimize_physical(N, th0, psi, ka, g0, mode)
        di_phys = 10.0 * math.log10(max(df_phys, 1e-12))

        df_full, _ = sdp_onaxis_cap_bound(180, ka, g0 / N, L=max(item["L"], 12), mode=mode)
        di_full = 10.0 * math.log10(df_full)

        di_t18_str = "   ---"
        t18_mean_db = t18_min_db = t18_max_db = None
        if N == 18 and th0 == 180:
            idx = np.arange(100)
            z_d = 1.0 - 2.0 * (idx + 0.5) / 100.0
            r_d = np.sqrt(1.0 - z_d * z_d)
            ph_d = idx * math.pi * (3.0 - math.sqrt(5.0))
            dirs = np.column_stack([r_d * np.cos(ph_d), r_d * np.sin(ph_d), z_d])
            dfs = [physical_array_df_wng(tammes18, ka, g0, u0=u, mode=mode, L=22) for u in dirs]
            t18_mean_db = 10.0 * math.log10(float(np.mean(dfs)))
            t18_min_db = 10.0 * math.log10(float(np.min(dfs)))
            t18_max_db = 10.0 * math.log10(float(np.max(dfs)))
            di_t18_str = f"{t18_mean_db:6.3f}±{(t18_max_db-t18_min_db)/2:.3f}"

        gap_db = di_cert - di_phys
        gap_pct = (df_cert / max(df_phys, 1e-12) - 1.0) * 100.0
        print(f"{name:24s} | {di_cert:11.4f} {di_phys:11.4f} {gap_db:8.4f} {gap_pct:5.2f}% | {di_full:11.4f} {di_t18_str:>14s}", flush=True)
        rows.append({
            **item,
            "df_cert_flt": df_cert,
            "df_phys_flt": df_phys,
            "di_phys_db": di_phys,
            "gap_db": gap_db,
            "gap_pct": gap_pct,
            "di_full_db": di_full,
            "di_full_exact_q_db": (di_cert if th0 == 180 else 10.0 * math.log10(float(Fraction(*json.load(open(f"certs_exact_q/full_{mode}_180_ka{int(round(ka))}_k{int(round(N/g0))}.json"))["df_cert"])))),
            "t18_mean_db": t18_mean_db,
            "t18_min_db": t18_min_db,
            "t18_max_db": t18_max_db,
        })

    with open("certs_exact_q/benchmark_table.json", "w") as f:
        json.dump({"tammes18_min_angle_deg": t18_ang, "rows": rows}, f, indent=2)
    print("Saved certs_exact_q/benchmark_table.json", flush=True)
