import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
import json, math
from probe_prong_b_dual import solve_dual_polynomial_sos_onaxis
from probe_prong_b_endfire import solve_endfire_cap_sos


def run_pareto_sweep():
    thetas = [15, 30, 45, 60, 75, 90, 120, 150, 180]
    ap_sweep = []
    for th in thetas:
        df_ob, _, _ = solve_dual_polynomial_sos_onaxis(th, 1.0, 4.0, L=10, mode="open")
        df_rb, _, _ = solve_dual_polynomial_sos_onaxis(th, 1.0, 4.0, L=10, mode="rigid")
        df_oe, _, _ = solve_endfire_cap_sos(th, 90, 1.0, 4.0, L=8, mode="open") if th < 180 else (df_ob, "ok", None)
        df_re, _, _ = solve_endfire_cap_sos(th, 90, 1.0, 4.0, L=8, mode="rigid") if th < 180 else (df_rb, "ok", None)
        rec = {
            "theta0": th,
            "open_broad_db": round(10*math.log10(df_ob), 4),
            "rigid_broad_db": round(10*math.log10(df_rb), 4),
            "open_end_db": round(10*math.log10(df_oe), 4),
            "rigid_end_db": round(10*math.log10(df_re), 4),
        }
        ap_sweep.append(rec)
        print(f"th={th:3d}: open_B={rec['open_broad_db']:6.3f}  rigid_B={rec['rigid_broad_db']:6.3f}  open_E={rec['open_end_db']:6.3f}  rigid_E={rec['rigid_end_db']:6.3f}", flush=True)

    wngs_ha = [-10, -6, -3, 0, 3, 5]
    pareto_ha = []
    for wdb in wngs_ha:
        g0 = 10.0 ** (wdb / 10.0)
        k = 4.0 / g0
        df_ob, _, _ = solve_dual_polynomial_sos_onaxis(30, 1.0, k, L=10, mode="open")
        df_oe, _, _ = solve_endfire_cap_sos(30, 90, 1.0, k, L=8, mode="open")
        df_re, _, _ = solve_endfire_cap_sos(30, 90, 1.0, k, L=8, mode="rigid")
        rec = {
            "wng_db": wdb,
            "open_broad_db": round(10*math.log10(df_ob), 4),
            "open_end_db": round(10*math.log10(df_oe), 4),
            "rigid_end_db": round(10*math.log10(df_re), 4),
        }
        pareto_ha.append(rec)
        print(f"WNG={wdb:3d} dB: open_B={rec['open_broad_db']:6.3f}  open_E={rec['open_end_db']:6.3f}  rigid_E={rec['rigid_end_db']:6.3f}", flush=True)

    json.dump({"aperture_sweep": ap_sweep, "pareto_ha": pareto_ha}, open("certs_exact_q/plot_data.json", "w"), indent=2)
    print("Saved certs_exact_q/plot_data.json OK", flush=True)

if __name__ == "__main__":
    run_pareto_sweep()
