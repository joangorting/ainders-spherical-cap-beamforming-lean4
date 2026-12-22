"""
Lean-to-Physics Provenance & 80-Digit Physical Attainment Verifier
(Read-only with respect to certs_exact_q/ and lean/; writes summary JSON to
validated_endfire_advantages.json with exact rational endpoints & directed formatting).
- Sets mp.mp.dps = 80 and mp.iv.dps = 80 throughout (mpmath pinned; exact finite
  binary-mantissa Fraction endpoints via validated_bessel_iv.py).
- Parses lean/SphericalCapBeamforming/FlagshipCerts.lean directly and verifies:
    1. Exhaustiveness & distinctness of all 4 `flagship_df_ceiling_*` theorems.
    2. Full argument binding of `e2e_check_*` (including `bR_* bI_* bErr_* cR_* cI_* cert_*`)
       AND full `flagship_df_ceiling_*` theorem body invocation of `endToEnd1D/2D_df_ceiling`.
    3. Exact match of `scale`, `r0_int`, `rho_int` with `lean_flagships.json` (`rho`, `r_lean`).
    4. Exact match of `L, N, gamma0, c0, s_ub, mode, ka, c_R, c_I` and `DF_UB >= df_cert`
       with archived JSON certificates, plus 80-digit outward `mpmath.iv` modal enclosures.
- Evaluates concrete physical 2-mic (exact symmetry) and 4-mic near-rim 30 deg endfire
  arrays in 80-digit mpmath.iv with strict positivity guards, exact rational serialization,
  directed decimal formatting, and explicit `require(...)` threshold acceptance checks.
"""
import os, re, json, math, shutil, subprocess
from fractions import Fraction
import numpy as np
import mpmath as mp
from validated_bessel_iv import validated_modal_enclosures_iv, iv_frac, iv_endpoints_exact_frac
from verify_all_certs_readonly import verify_cert_readonly, json_load_strict, EXPECTED_CERT_MANIFEST

mp.mp.dps = 80
mp.iv.dps = 80

def require(cond, msg):
    if not cond:
        raise RuntimeError(f"PROVENANCE CHECK FAILED: {msg}")

def frac(p, label="rational"):
    require(
        isinstance(p, list) and len(p) == 2
        and type(p[0]) is int and type(p[1]) is int
        and p[1] > 0,
        f"{label}: expected strict [int, pos_int] rational pair, got {p!r}",
    )
    return Fraction(p[0], p[1])

def fmt_dec_floor(q: Fraction, ndigits: int = 6) -> str:
    """Exact directed-downward decimal string from a Python Fraction (ZERO float rounding!)."""
    scale = 10 ** ndigits
    # Python // is mathematical floor division for integers!
    n = (q.numerator * scale) // q.denominator
    neg = n < 0
    a = -n if neg else n
    ip, fp = divmod(a, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{ndigits}d}"

def fmt_dec_ceil(q: Fraction, ndigits: int = 6) -> str:
    """Exact directed-upward decimal string from a Python Fraction (ZERO float rounding!)."""
    scale = 10 ** ndigits
    n = -((-q.numerator * scale) // q.denominator)
    neg = n < 0
    a = -n if neg else n
    ip, fp = divmod(a, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{ndigits}d}"

def parse_qint_list(src, def_name):
    m = re.search(rf"^def {re.escape(def_name)} : List QInt := \[(.*?)\]\s*$", src, re.S | re.M)
    require(m is not None, f"Could not parse strict {def_name} from FlagshipCerts.lean")
    body = m.group(1).strip()
    require(len(body) > 0, f"Empty list in {def_name}")
    elem_pat = re.compile(r"^\s*⟨(-?\d+),\s*(\d+)⟩\s*$")
    raw_items = re.split(r"(?<=⟩)\s*,\s*", body)
    out = []
    for idx, tok in enumerate(raw_items):
        em = elem_pat.match(tok)
        require(em is not None, f"Malformed/unrecognized element #{idx} in {def_name}: {tok!r}")
        out.append(Fraction(int(em.group(1)), int(em.group(2)) + 1))
    return out

EXPECTED_FLAGSHIP_MANIFEST = {
    "hearing_aid_broadside_30_open": ("1d", "open_30_ka1_N4_g1.json", "open", 30, 0, Fraction(1, 1), 4, Fraction(1, 1), 10),
    "hearing_aid_broadside_30_rigid": ("1d", "rigid_30_ka1_N4_g1.json", "rigid", 30, 0, Fraction(1, 1), 4, Fraction(1, 1), 10),
    "sphere18_fullsphere_open": ("1d", "open_180_ka2_N18_g4.json", "open", 180, 0, Fraction(2, 1), 18, Fraction(4, 1), 12),
    "hearing_aid_endfire_bte_30_open": ("2d", "lean_end_open_30_ka1_N2_g1.json", "open", 30, 90, Fraction(1, 1), 2, Fraction(1, 1), 8),
}
EXPECTED_FLAGSHIP_META_KEYS = {
    "lean_name", "source_json", "kind", "mode", "ka", "L", "N", "gamma0", "c0",
    "r_lean", "rho", "DF_UB", "DF_UB_flt", "DI_UB_db",
}

def strip_lean_comments(src):
    """Strip nested Lean block comments (/- ... -/) and line comments (-- ...) cleanly so shadowed text cannot fool regexes."""
    out = []
    i, n = 0, len(src)
    depth = 0
    in_str = False
    while i < n:
        if depth == 0 and not in_str:
            if src[i] == '"':
                in_str = True
                out.append(src[i]); i += 1
            elif src[i:i+2] == "/-":
                depth = 1; i += 2
            elif src[i:i+2] == "--":
                while i < n and src[i] != "\n":
                    i += 1
            else:
                out.append(src[i]); i += 1
        elif in_str:
            if src[i] == "\\" and i + 1 < n:
                out.append(src[i:i+2]); i += 2
            else:
                if src[i] == '"':
                    in_str = False
                out.append(src[i]); i += 1
        else:
            if src[i:i+2] == "/-":
                depth += 1; i += 2
            elif src[i:i+2] == "-/":
                depth -= 1; i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
    require(depth == 0, "Unterminated Lean block comment in FlagshipCerts.lean")
    return "".join(out)

def qint_lit(q):
    require(q.denominator >= 1, f"Invalid Fraction denominator: {q}")
    return f"(⟨{q.numerator}, {q.denominator - 1}⟩ : QInt)"

def qint_list_lit(qs):
    return "[" + ", ".join(f"⟨{q.numerator}, {q.denominator - 1}⟩" for q in qs) + "]"

def verify_lean_kernel_signatures(specs):
    """
    Zero-trust Lean 4.36.0 kernel signature & axiom audit via `lake env lean --stdin` (read-only).
    Independently constructs the exact mathematical theorem type for every flagship theorem
    with ZERO extra hypotheses and forces the Lean kernel to type-check
    `example : <expected_type> := @flagship_df_ceiling_<nm>` plus `#print axioms`.
    """
    lines = [
        "import SphericalCapBeamforming.FlagshipCerts",
        "open scoped ComplexConjugate",
        "open SphericalCapBeamforming",
        "",
    ]
    for sp in specs:
        nm = sp["nm"]
        L = sp["L"]
        N = sp["N"]
        c0_s = qint_lit(sp["c0"])
        g0_s = qint_lit(sp["gamma0"])
        eps_s = qint_lit(sp["epsL"])
        ub_s = qint_lit(sp["DF_UB"])
        if sp["kind"] == "1d":
            lines.append(f"""example :
  ∀ (r_z : Fin {N} → ℝ)
    (_h_cap : ∀ j : Fin {N}, {c0_s}.toReal ≤ r_z j ∧ r_z j ≤ 1)
    (w d : Fin {N} → ℂ)
    (b_true : Fin {L + 1} → ℂ)
    (_h_b_enc : ∀ l : Fin {L + 1},
      ‖b_true l - (((getQ bR_{nm} l).toReal : ℂ) + ((getQ bI_{nm} l).toReal : ℂ) * Complex.I)‖ ≤ (getQ bErr_{nm} l).toReal)
    (_h_tail : ∀ j : Fin {N},
      ‖d j - ∑ l : Fin {L + 1}, ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) (r_z j) : ℂ)‖ ≤ {eps_s}.toReal)
    (_h_dist : ∑ j : Fin {N}, conj (w j) * d j = 1)
    (_h_wng : ∑ j : Fin {N}, ‖w j‖ ^ 2 ≤ 1 / {g0_s}.toReal)
    (P_diff : ℝ)
    (_h_parseval :
      ∑ l : Fin {L + 1}, (1 / (2 * (l : ℕ) + 1 : ℝ)) * ‖Complex.I ^ (l : ℕ) * b_true l‖ ^ 2 *
        ‖∑ j : Fin {N}, conj (w j) *
          ((legendreP (l : ℕ) (r_z j) / (1 / (2 * (l : ℕ) + 1 : ℝ)) : ℝ) : ℂ)‖ ^ 2 ≤ P_diff),
    1 / P_diff ≤ {ub_s}.toReal :=
  @SphericalCapBeamforming.flagship_df_ceiling_{nm}
#print axioms SphericalCapBeamforming.flagship_df_ceiling_{nm}""")
        else:
            lines.append(f"""example :
  ∀ (r : Fin {N} → ℝ × ℝ × ℝ)
    (_h_sph : ∀ j : Fin {N}, (r j).1 ^ 2 + (r j).2.1 ^ 2 + (r j).2.2 ^ 2 = 1)
    (_h_cap : ∀ j : Fin {N}, {c0_s}.toReal ≤ (r j).2.2)
    (w d : Fin {N} → ℂ)
    (b_true : Fin {L + 1} → ℂ)
    (_h_b_enc : ∀ l : Fin {L + 1},
      ‖b_true l - (((getQ bR_{nm} l).toReal : ℂ) + ((getQ bI_{nm} l).toReal : ℂ) * Complex.I)‖ ≤ (getQ bErr_{nm} l).toReal)
    (_h_tail : ∀ j : Fin {N},
      ‖d j - ∑ l : Fin {L + 1}, ((2 * (l : ℕ) + 1 : ℝ) : ℂ) * Complex.I ^ (l : ℕ) *
        b_true l * (legendreP (l : ℕ) (r j).1 : ℂ)‖ ≤ {eps_s}.toReal)
    (_h_dist : ∑ j : Fin {N}, conj (w j) * d j = 1)
    (_h_wng : ∑ j : Fin {N}, ‖w j‖ ^ 2 ≤ 1 / {g0_s}.toReal)
    (P_diff : ℝ)
    (_h_parseval :
      (∑ idx : Fin (evenModesList {L}).length,
        (harmonicNuQ ((evenModesList {L})[idx]).1 ((evenModesList {L})[idx]).2).toReal *
          ‖Complex.I ^ ((evenModesList {L})[idx]).1 *
            b_true ⟨((evenModesList {L})[idx]).1, evenModesList_fst_lt {L} idx⟩‖ ^ 2 *
          ‖∑ j : Fin {N}, conj (w j) *
            ((evalPoly2Q (harmonicPoly2Q ((evenModesList {L})[idx]).1 ((evenModesList {L})[idx]).2) (r j).1 (r j).2.2 /
              (harmonicNuQ ((evenModesList {L})[idx]).1 ((evenModesList {L})[idx]).2).toReal : ℝ) : ℂ)‖ ^ 2) ≤ P_diff),
    1 / P_diff ≤ {ub_s}.toReal :=
  @SphericalCapBeamforming.flagship_df_ceiling_{nm}
#print axioms SphericalCapBeamforming.flagship_df_ceiling_{nm}""")
        # Kernel-checked definitional equality of ALL actual Lean data lists AND certificate scalars + e2e_check_* signature!
        lines.append(f"example : bR_{nm} = {qint_list_lit(sp['bR'])} := rfl")
        lines.append(f"example : bI_{nm} = {qint_list_lit(sp['bI'])} := rfl")
        lines.append(f"example : bErr_{nm} = {qint_list_lit(sp['bErr'])} := rfl")
        lines.append(f"example : cR_{nm} = {qint_list_lit(sp['cR'])} := rfl")
        lines.append(f"example : cI_{nm} = {qint_list_lit(sp['cI'])} := rfl")
        lines.append(f"example : cert_{nm}.scale = {sp['scale_i']} := rfl")
        lines.append(f"example : cert_{nm}.r0_int = {sp['r0_i']} := rfl")
        lines.append(f"example : cert_{nm}.rho_int = {sp['rho_i']} := rfl")
        s_ub_s = qint_lit(sp["s_ub"])
        err_s = qint_lit(sp["err_round"])
        if sp["kind"] == "1d":
            lines.append(f"example : checkEndToEnd1D {L} {N} {c0_s} {g0_s} {s_ub_s} {eps_s} {err_s} {ub_s} bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} = true := e2e_check_{nm}")
        else:
            sx_s = qint_lit(sp["sx"])
            lines.append(f"example : checkEndToEnd2D {L} {N} {c0_s} {sx_s} {g0_s} {s_ub_s} {eps_s} {err_s} {ub_s} bR_{nm} bI_{nm} bErr_{nm} cR_{nm} cI_{nm} cert_{nm} = true := e2e_check_{nm}")
            lines.append(f"#print axioms SphericalCapBeamforming.hw1_nonneg_{nm}")
        lines.append(f"#print axioms SphericalCapBeamforming.e2e_check_{nm}")
    lean_script = "\n".join(lines) + "\n"
    env = dict(os.environ)
    lake_bin = shutil.which("lake")
    if lake_bin is None:
        for cand_home in [os.environ.get("ELAN_HOME", ""), os.path.expanduser("~/.elan"), os.path.expanduser("~/openai-math-lab/.elan")]:
            if cand_home and os.path.isfile(os.path.join(cand_home, "bin", "lake")):
                lake_bin = os.path.join(cand_home, "bin", "lake")
                env["ELAN_HOME"] = cand_home
                env["PATH"] = f"{os.path.join(cand_home, 'bin')}:{env.get('PATH', '')}"
                break
    require(lake_bin is not None, "Could not locate `lake` executable for Lean 4 kernel signature check")
    # 1. Freshness gate: refuse stale .olean files if ANY Lean source was modified after build!
    fresh_proc = subprocess.run(
        [lake_bin, "build", "--no-build", "SphericalCapBeamforming"],
        text=True,
        capture_output=True,
        cwd="lean",
        env=env,
    )
    require(fresh_proc.returncode == 0,
            f"Stale or unbuilt Lean .olean detected (`lake build --no-build` failed rc={fresh_proc.returncode}):\n{fresh_proc.stdout}\n{fresh_proc.stderr}")
    # 2. Kernel type + definitional list equality + axiom audit
    proc = subprocess.run(
        [lake_bin, "env", "lean", "--stdin"],
        input=lean_script,
        text=True,
        capture_output=True,
        cwd="lean",
        env=env,
    )
    require(proc.returncode == 0, f"Lean kernel signature verification FAILED (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    def _assert_std_axioms(decl_fqn):
        m_zero = re.search(rf"'{re.escape(decl_fqn)}' does not depend on any axioms", proc.stdout)
        if m_zero is not None:
            return
        m_ax = re.search(rf"'{re.escape(decl_fqn)}' depends on axioms: \[(.*?)\]", proc.stdout, re.S)
        require(m_ax is not None, f"Missing #print axioms output for {decl_fqn}:\n{proc.stdout}")
        axs = {a.strip() for a in m_ax.group(1).split(",") if a.strip()}
        require(axs <= allowed_axioms, f"Forbidden axioms in {decl_fqn}: {axs - allowed_axioms}")

    for sp in specs:
        nm = sp["nm"]
        _assert_std_axioms(f"SphericalCapBeamforming.flagship_df_ceiling_{nm}")
        _assert_std_axioms(f"SphericalCapBeamforming.e2e_check_{nm}")
        if sp["kind"] == "2d":
            _assert_std_axioms(f"SphericalCapBeamforming.hw1_nonneg_{nm}")
    print(f"  [PASS] LEAN 4 KERNEL SIGNATURE, LIST/SCALAR RFL & AXIOM VERIFICATION ({len(specs)}/{len(specs)} exact types + e2e_check, strictly standard axioms)")

def parse_cert_scalars(src, nm):
    m = re.search(
        rf"def cert_{re.escape(nm)} : (?:LukacsCert1D|PutinarCert2D) :=\s*"
        rf"\{{\s*scale := (\d+),\s*r0_int := (-?\d+),\s*rho_int := (-?\d+),",
        src, re.S
    )
    require(m is not None, f"Could not parse cert_{nm} scalars")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))

def parse_e2e_and_theorem_binding(src, nm, kind):
    q_pat = r"\(⟨(-?\d+), (\d+)⟩ : QInt\)"
    if kind == "1d":
        args_pat = rf"(\d+) (\d+) {q_pat} {q_pat} {q_pat} {q_pat} {q_pat} {q_pat}"
        chk_pat = (rf"theorem e2e_check_{re.escape(nm)} :\s*"
                   rf"checkEndToEnd1D {args_pat}\s+"
                   rf"bR_{re.escape(nm)} bI_{re.escape(nm)} bErr_{re.escape(nm)} "
                   rf"cR_{re.escape(nm)} cI_{re.escape(nm)} cert_{re.escape(nm)} = true := by decide")
        m_chk = re.search(chk_pat, src, re.S)
        require(m_chk is not None, f"Could not bind full e2e_check_{nm} call")
        g = m_chk.groups()

        # Strict exact-signature check on flagship_df_ceiling_{nm} (ZERO wildcards; rejects any extra hypothesis like False!)
        L_i, N_i = int(g[0]), int(g[1])
        c0_lit = rf"\(⟨{g[2]}, {g[3]}⟩ : QInt\)"
        g0_lit = rf"\(⟨{g[4]}, {g[5]}⟩ : QInt\)"
        eps_lit = rf"\(⟨{g[8]}, {g[9]}⟩ : QInt\)"
        body_pat = (
            rf"theorem flagship_df_ceiling_{re.escape(nm)}\s+"
            rf"\(r_z : Fin {N_i} → ℝ\)\s+"
            rf"\(h_cap : ∀ j : Fin {N_i}, {c0_lit}\.toReal ≤ r_z j ∧ r_z j ≤ 1\)\s+"
            rf"\(w d : Fin {N_i} → ℂ\)\s+"
            rf"\(b_true : Fin {L_i + 1} → ℂ\)\s+"
            rf"\(h_b_enc : ∀ l : Fin {L_i + 1},\s*"
            rf"‖b_true l - \(\(\(getQ bR_{re.escape(nm)} l\)\.toReal : ℂ\) \+ \(\(getQ bI_{re.escape(nm)} l\)\.toReal : ℂ\) \* Complex\.I\)‖ ≤ \(getQ bErr_{re.escape(nm)} l\)\.toReal\)\s+"
            rf"\(h_tail : ∀ j : Fin {N_i},\s*"
            rf"‖d j - ∑ l : Fin {L_i + 1}, \(\(2 \* \(l : ℕ\) \+ 1 : ℝ\) : ℂ\) \* Complex\.I \^ \(l : ℕ\) \*\s*"
            rf"b_true l \* \(legendreP \(l : ℕ\) \(r_z j\) : ℂ\)‖ ≤ {eps_lit}\.toReal\)\s+"
            rf"\(h_dist : ∑ j : Fin {N_i}, conj \(w j\) \* d j = 1\)\s+"
            rf"\(h_wng : ∑ j : Fin {N_i}, ‖w j‖ \^ 2 ≤ 1 / {g0_lit}\.toReal\)\s+"
            rf"\(P_diff : ℝ\)\s+"
            rf"\(h_parseval :\s*"
            rf"∑ l : Fin {L_i + 1}, \(1 / \(2 \* \(l : ℕ\) \+ 1 : ℝ\)\) \* ‖Complex\.I \^ \(l : ℕ\) \* b_true l‖ \^ 2 \*\s*"
            rf"‖∑ j : Fin {N_i}, conj \(w j\) \*\s*"
            rf"\(\(legendreP \(l : ℕ\) \(r_z j\) / \(1 / \(2 \* \(l : ℕ\) \+ 1 : ℝ\)\) : ℝ\) : ℂ\)‖ \^ 2 ≤ P_diff\) :\s*"
            rf"1 / P_diff ≤ {q_pat}\.toReal :=\s*"
            rf"endToEnd1D_df_ceiling {args_pat}\s+"
            rf"bR_{re.escape(nm)} bI_{re.escape(nm)} bErr_{re.escape(nm)} "
            rf"cR_{re.escape(nm)} cI_{re.escape(nm)} cert_{re.escape(nm)} e2e_check_{re.escape(nm)}"
        )
        m_body = re.search(body_pat, src, re.S)
        require(m_body is not None, f"flagship_df_ceiling_{nm} does not bind endToEnd1D_df_ceiling + e2e_check_{nm}")
        gb = m_body.groups()
        require(gb[0] == g[12] and gb[1] == g[13], f"DF_UB conclusion mismatch in flagship_df_ceiling_{nm}")
        require(gb[2:] == g, f"Argument mismatch between e2e_check_{nm} and flagship_df_ceiling_{nm}")

        return {
            "L": int(g[0]), "N": int(g[1]),
            "c0": Fraction(int(g[2]), int(g[3]) + 1),
            "gamma0": Fraction(int(g[4]), int(g[5]) + 1),
            "s_ub": Fraction(int(g[6]), int(g[7]) + 1),
            "epsL": Fraction(int(g[8]), int(g[9]) + 1),
            "err_round": Fraction(int(g[10]), int(g[11]) + 1),
            "DF_UB": Fraction(int(g[12]), int(g[13]) + 1),
        }
    else:
        args_pat = rf"(\d+) (\d+) {q_pat} {q_pat} {q_pat} {q_pat} {q_pat} {q_pat} {q_pat}"
        chk_pat = (rf"theorem e2e_check_{re.escape(nm)} :\s*"
                   rf"checkEndToEnd2D {args_pat}\s+"
                   rf"bR_{re.escape(nm)} bI_{re.escape(nm)} bErr_{re.escape(nm)} "
                   rf"cR_{re.escape(nm)} cI_{re.escape(nm)} cert_{re.escape(nm)} = true := by decide")
        m_chk = re.search(chk_pat, src, re.S)
        require(m_chk is not None, f"Could not bind full e2e_check_{nm} call")
        g = m_chk.groups()

        L_i, N_i = int(g[0]), int(g[1])
        c0_lit = rf"\(⟨{g[2]}, {g[3]}⟩ : QInt\)"
        g0_lit = rf"\(⟨{g[6]}, {g[7]}⟩ : QInt\)"
        eps_lit = rf"\(⟨{g[10]}, {g[11]}⟩ : QInt\)"
        body_pat = (
            rf"theorem flagship_df_ceiling_{re.escape(nm)}\s+"
            rf"\(r : Fin {N_i} → ℝ × ℝ × ℝ\)\s+"
            rf"\(h_sph : ∀ j : Fin {N_i}, \(r j\)\.1 \^ 2 \+ \(r j\)\.2\.1 \^ 2 \+ \(r j\)\.2\.2 \^ 2 = 1\)\s+"
            rf"\(h_cap : ∀ j : Fin {N_i}, {c0_lit}\.toReal ≤ \(r j\)\.2\.2\)\s+"
            rf"\(w d : Fin {N_i} → ℂ\)\s+"
            rf"\(b_true : Fin {L_i + 1} → ℂ\)\s+"
            rf"\(h_b_enc : ∀ l : Fin {L_i + 1},\s*"
            rf"‖b_true l - \(\(\(getQ bR_{re.escape(nm)} l\)\.toReal : ℂ\) \+ \(\(getQ bI_{re.escape(nm)} l\)\.toReal : ℂ\) \* Complex\.I\)‖ ≤ \(getQ bErr_{re.escape(nm)} l\)\.toReal\)\s+"
            rf"\(h_tail : ∀ j : Fin {N_i},\s*"
            rf"‖d j - ∑ l : Fin {L_i + 1}, \(\(2 \* \(l : ℕ\) \+ 1 : ℝ\) : ℂ\) \* Complex\.I \^ \(l : ℕ\) \*\s*"
            rf"b_true l \* \(legendreP \(l : ℕ\) \(r j\)\.1 : ℂ\)‖ ≤ {eps_lit}\.toReal\)\s+"
            rf"\(h_dist : ∑ j : Fin {N_i}, conj \(w j\) \* d j = 1\)\s+"
            rf"\(h_wng : ∑ j : Fin {N_i}, ‖w j‖ \^ 2 ≤ 1 / {g0_lit}\.toReal\)\s+"
            rf"\(P_diff : ℝ\)\s+"
            rf"\(h_parseval :\s*"
            rf"\(∑ idx : Fin \(evenModesList {L_i}\)\.length,\s*"
            rf"\(harmonicNuQ \(\(evenModesList {L_i}\)\[idx\]\)\.1 \(\(evenModesList {L_i}\)\[idx\]\)\.2\)\.toReal \*\s*"
            rf"‖Complex\.I \^ \(\(evenModesList {L_i}\)\[idx\]\)\.1 \*\s*"
            rf"b_true ⟨\(\(evenModesList {L_i}\)\[idx\]\)\.1, evenModesList_fst_lt {L_i} idx⟩‖ \^ 2 \*\s*"
            rf"‖∑ j : Fin {N_i}, conj \(w j\) \*\s*"
            rf"\(\(evalPoly2Q \(harmonicPoly2Q \(\(evenModesList {L_i}\)\[idx\]\)\.1 \(\(evenModesList {L_i}\)\[idx\]\)\.2\) \(r j\)\.1 \(r j\)\.2\.2 /\s*"
            rf"\(harmonicNuQ \(\(evenModesList {L_i}\)\[idx\]\)\.1 \(\(evenModesList {L_i}\)\[idx\]\)\.2\)\.toReal : ℝ\) : ℂ\)‖ \^ 2\) ≤ P_diff\) :\s*"
            rf"1 / P_diff ≤ {q_pat}\.toReal :=\s*"
            rf"endToEnd2D_df_ceiling {args_pat}\s+"
            rf"bR_{re.escape(nm)} bI_{re.escape(nm)} bErr_{re.escape(nm)} "
            rf"cR_{re.escape(nm)} cI_{re.escape(nm)} cert_{re.escape(nm)} e2e_check_{re.escape(nm)} hw1_nonneg_{re.escape(nm)}"
        )
        m_body = re.search(body_pat, src, re.S)
        require(m_body is not None, f"flagship_df_ceiling_{nm} does not bind endToEnd2D_df_ceiling + e2e_check_{nm}")
        gb = m_body.groups()
        require(gb[0] == g[14] and gb[1] == g[15], f"DF_UB conclusion mismatch in flagship_df_ceiling_{nm}")
        require(gb[2:] == g, f"Argument mismatch between e2e_check_{nm} and flagship_df_ceiling_{nm}")

        return {
            "L": int(g[0]), "N": int(g[1]),
            "c0": Fraction(int(g[2]), int(g[3]) + 1),
            "sx": Fraction(int(g[4]), int(g[5]) + 1),
            "gamma0": Fraction(int(g[6]), int(g[7]) + 1),
            "s_ub": Fraction(int(g[8]), int(g[9]) + 1),
            "epsL": Fraction(int(g[10]), int(g[11]) + 1),
            "err_round": Fraction(int(g[12]), int(g[13]) + 1),
            "DF_UB": Fraction(int(g[14]), int(g[15]) + 1),
        }

def iv_db_bounds(df_iv):
    """Exact outward-rounded (di_lo_frac, di_hi_frac) in dB via 80-digit mp.iv.log."""
    mp.mp.dps = 80
    mp.iv.dps = 80
    df_lo, _ = iv_endpoints_exact_frac(df_iv)
    require(df_lo > 0, f"Non-positive DF lower endpoint before log: {df_lo}")
    ln10_iv = mp.iv.log(mp.iv.mpf(10))
    ln10_lo, _ = iv_endpoints_exact_frac(ln10_iv)
    require(ln10_lo > 0, "Non-positive ln(10) lower endpoint")
    di_iv = mp.iv.mpf(10) * mp.iv.log(df_iv) / ln10_iv
    return iv_endpoints_exact_frac(di_iv)

def verify_lean_provenance():
    lean_src = strip_lean_comments(open("lean/SphericalCapBeamforming/FlagshipCerts.lean").read())
    meta = json_load_strict("certs_exact_q/lean_flagships.json")
    require(isinstance(meta, list) and len(meta) == 4, f"Expected 4 Lean flagships, got {len(meta) if isinstance(meta, list) else type(meta)}")

    # Exhaustiveness, distinctness & immutable manifest check across ALL exported flagship theorems!
    exported = re.findall(r"^theorem flagship_df_ceiling_([a-zA-Z0-9_]+)", lean_src, re.M)
    meta_names = [m["lean_name"] for m in meta]
    require(len(exported) == 4 and len(set(exported)) == 4, f"Duplicate or missing flagship theorems: {exported}")
    require(set(exported) == set(meta_names) == set(EXPECTED_FLAGSHIP_MANIFEST.keys()),
            f"Flagship theorem manifest mismatch: {exported} vs {meta_names}")

    print(f"=== 1. FULL LEAN-TO-PHYSICS & JSON PROVENANCE CHECK (mpmath {mp.__version__}, 80-digit mp.iv) ===")
    cos30_lo, _ = iv_endpoints_exact_frac(mp.iv.cos(mp.iv.pi / 6))
    lean_df_ubs = {}
    kernel_specs = []
    for item in meta:
        require(isinstance(item, dict) and set(item.keys()) == EXPECTED_FLAGSHIP_META_KEYS,
                f"Unexpected/missing keys in lean_flagships.json entry: {item.keys() if isinstance(item, dict) else type(item)}")
        nm = item["lean_name"]
        exp_kind, exp_src, exp_mode, exp_th0, exp_psi, exp_ka, exp_N, exp_g0, exp_L = EXPECTED_FLAGSHIP_MANIFEST[nm]
        kind = item["kind"]
        mode = item["mode"]
        ka_f = frac(item["ka"], f"{nm}.ka")
        require(type(item["L"]) is int and type(item["N"]) is int,
                f"Non-integer L/N in lean_flagships.json for {nm}: L={item['L']!r}, N={item['N']!r}")
        require(kind == exp_kind and item["source_json"] == exp_src and mode == exp_mode
                and ka_f == exp_ka and item["L"] == exp_L and item["N"] == exp_N
                and frac(item["gamma0"], f"{nm}.gamma0") == exp_g0,
                f"Flagship manifest mismatch for {nm}")
        hdr = parse_e2e_and_theorem_binding(lean_src, nm, kind)
        scale_i, r0_i, rho_i = parse_cert_scalars(lean_src, nm)
        require(scale_i > 0 and r0_i > 0 and rho_i >= 0, f"Invalid cert scalars in {nm}")
        rho_q = Fraction(rho_i, scale_i)
        r_lean_q = Fraction(r0_i + rho_i, scale_i)
        require(abs(float(rho_q) - item["rho"]) <= 1e-12, f"rho mismatch vs lean_flagships.json in {nm}")
        require(abs(float(r_lean_q) - item["r_lean"]) <= 1e-12, f"r_lean mismatch vs lean_flagships.json in {nm}")

        bR_lean = parse_qint_list(lean_src, f"bR_{nm}")
        bI_lean = parse_qint_list(lean_src, f"bI_{nm}")
        bErr_lean = parse_qint_list(lean_src, f"bErr_{nm}")
        cR_lean = parse_qint_list(lean_src, f"cR_{nm}")
        cI_lean = parse_qint_list(lean_src, f"cI_{nm}")

        cert_path = f"certs_exact_q/{item['source_json']}"
        verify_cert_readonly(cert_path, run_mc=False, expected_regime=EXPECTED_CERT_MANIFEST[item["source_json"]])
        cert_json = json_load_strict(cert_path)
        require(cert_json["psi_deg"] == exp_psi and cert_json["theta0_deg"] == exp_th0, f"psi_deg/theta0 mismatch in {nm}")
        require(hdr["L"] == cert_json["L"] == item["L"], f"L mismatch in {nm}")
        require(hdr["N"] == cert_json["N"] == item["N"], f"N mismatch in {nm}")
        require(hdr["gamma0"] == frac(cert_json["gamma0"]) == frac(item["gamma0"]), f"gamma0 mismatch in {nm}")
        require(hdr["c0"] == frac(cert_json["c0"]) == frac(item["c0"]), f"c0 mismatch in {nm}")
        require(hdr["s_ub"] == frac(cert_json["s_ub"]), f"s_ub mismatch in {nm}")
        require(mode == cert_json["mode"], f"mode mismatch in {nm}")
        require(ka_f == frac(cert_json["ka"]), f"ka mismatch in {nm}")
        require(hdr["DF_UB"] == frac(item["DF_UB"]), f"DF_UB mismatch vs lean_flagships.json in {nm}")
        require(hdr["DF_UB"] >= frac(cert_json["df_cert"]), f"Lean DF_UB < JSON df_cert in {nm}")
        if kind == "2d":
            require(hdr["sx"] > 0 and Fraction(1) - hdr["c0"] ** 2 <= hdr["sx"] ** 2, f"sx bound failed in {nm}")

        L = hdr["L"]
        require(len(bR_lean) == L + 1 and len(bI_lean) == L + 1 and len(bErr_lean) == L + 1, f"modal len in {nm}")
        theta0 = cert_json["theta0_deg"]
        if theta0 == 30:
            require(hdr["c0"] > 0 and 4 * hdr["c0"] ** 2 <= 3 and hdr["c0"] <= cos30_lo, f"c0 > sqrt(3)/2 in {nm}")
        elif theta0 == 180:
            require(hdr["c0"] == Fraction(-1), f"c0 != -1 for 180 deg in {nm}")
        else:
            raise RuntimeError(f"Unexpected theta0={theta0}")

        bR_iv, bI_iv, bErr_iv, epsL_iv = validated_modal_enclosures_iv(L, ka_f, mode=mode)
        max_ratio = Fraction(0)
        for l in range(L + 1):
            dist_hi = bErr_iv[l] + abs(bR_iv[l] - bR_lean[l]) + abs(bI_iv[l] - bI_lean[l])
            require(dist_hi <= bErr_lean[l], f"Modal enclosure FAILED at l={l} in {nm}")
            if dist_hi / bErr_lean[l] > max_ratio:
                max_ratio = dist_hi / bErr_lean[l]
        require(hdr["epsL"] >= epsL_iv, f"Tail bound epsL too small in {nm}")

        cR_json = [frac(p) for p in cert_json["c_R"]]
        cI_json = [frac(p) for p in cert_json["c_I"]]
        require(cR_lean == cR_json and cI_lean == cI_json, f"cR/cI mismatch in {nm}")

        lean_df_ubs[nm] = hdr["DF_UB"]
        _, di_hi_f = iv_db_bounds(iv_frac(hdr["DF_UB"]))
        require(isinstance(item["DF_UB_flt"], (int, float)) and type(item["DF_UB_flt"]) is not bool and math.isfinite(item["DF_UB_flt"])
                and abs(item["DF_UB_flt"] - float(hdr["DF_UB"])) <= 1e-12,
                f"DF_UB_flt mismatch in lean_flagships.json for {nm}")
        require(isinstance(item["DI_UB_db"], (int, float)) and type(item["DI_UB_db"]) is not bool and math.isfinite(item["DI_UB_db"])
                and abs(item["DI_UB_db"] - float(di_hi_f)) <= 1e-10,
                f"DI_UB_db mismatch in lean_flagships.json for {nm}")
        kernel_specs.append({
            "nm": nm, "kind": kind, "L": L, "N": hdr["N"],
            "c0": hdr["c0"], "gamma0": hdr["gamma0"], "s_ub": hdr["s_ub"],
            "epsL": hdr["epsL"], "err_round": hdr["err_round"], "DF_UB": hdr["DF_UB"],
            "sx": hdr.get("sx"),
            "scale_i": scale_i, "r0_i": r0_i, "rho_i": rho_i,
            "bR": bR_lean, "bI": bI_lean, "bErr": bErr_lean,
            "cR": cR_lean, "cI": cI_lean,
        })
        print(f"  [PASS] {nm:32s} | full binding + scalars + JSON + 80d iv | max(iv/rad)={fmt_dec_ceil(max_ratio,4)} | DF_UB={hdr['DF_UB']} (<= {fmt_dec_ceil(di_hi_f,6)} dB)")
    verify_lean_kernel_signatures(kernel_specs)
    print("ALL 4/4 LEAN END-TO-END CERTIFICATES PASS KERNEL SIGNATURE, AXIOM, SCALAR, JSON & 80-DIGIT MP.IV PROVENANCE!\n")
    return lean_df_ubs

def eval_physical_array_iv(r_iv_raw, ka_f, mode, u0, gamma0_f, L_eval=24):
    """
    Rigorous 80-digit mpmath.iv evaluation of a physical N-sensor array given as
    exact mp.iv 3D vectors (normalized to S^2 strictly inside S^2(30 deg)), with
    strict positivity guards on all denominators/logs and exact Fraction return values!
    """
    mp.mp.dps = 80
    mp.iv.dps = 80
    N = len(r_iv_raw)
    _, cos30_hi = iv_endpoints_exact_frac(mp.iv.cos(mp.iv.pi / 6))

    r_iv = []
    for xv, yv, zv in r_iv_raw:
        nrm2 = xv * xv + yv * yv + zv * zv
        nrm2_lo, _ = iv_endpoints_exact_frac(nrm2)
        require(nrm2_lo > 0, "Zero-norm sensor vector")
        nrm = mp.iv.sqrt(nrm2)
        xn, yn, zn = xv / nrm, yv / nrm, zv / nrm
        zn_lo, _ = iv_endpoints_exact_frac(zn)
        require(zn_lo >= cos30_hi, f"Sensor z_lo < cos_hi(30 deg)")
        r_iv.append((xn, yn, zn))

    bR_e, bI_e, bErr_e, eps_tail_q = validated_modal_enclosures_iv(L_eval, ka_f, mode=mode)
    b_iv = []
    for l in range(L_eval + 1):
        rr_iv = iv_frac(bErr_e[l])
        err_box = mp.iv.mpf([-rr_iv.b, rr_iv.b])
        b_iv.append(mp.iv.mpc(iv_frac(bR_e[l]) + err_box, iv_frac(bI_e[l]) + err_box))
    eps_iv = iv_frac(eps_tail_q)
    eps_box = mp.iv.mpf([-eps_iv.b, eps_iv.b])
    gt_iv = eps_iv * eps_iv
    gt_box = mp.iv.mpf([-gt_iv.b, gt_iv.b])

    def legP_iv(Lmax, t):
        P = [mp.iv.mpf(1)]
        if Lmax >= 1: P.append(t)
        for l in range(1, Lmax):
            P.append(((2 * l + 1) * t * P[-1] - l * P[-2]) / (l + 1))
        return P

    u0_iv = tuple(mp.iv.mpf(v) for v in u0)
    d_iv = []
    for j in range(N):
        dot_u = r_iv[j][0] * u0_iv[0] + r_iv[j][1] * u0_iv[1] + r_iv[j][2] * u0_iv[2]
        P = legP_iv(L_eval, dot_u)
        s = mp.iv.mpc(0, 0)
        for l in range(L_eval + 1):
            il = [mp.iv.mpc(1, 0), mp.iv.mpc(0, 1), mp.iv.mpc(-1, 0), mp.iv.mpc(0, -1)][l % 4]
            s += (2 * l + 1) * il * b_iv[l] * P[l]
        s += mp.iv.mpc(eps_box, eps_box)
        d_iv.append(s)

    G_iv = [[None] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            dot_ij = r_iv[i][0] * r_iv[j][0] + r_iv[i][1] * r_iv[j][1] + r_iv[i][2] * r_iv[j][2]
            P = legP_iv(L_eval, dot_ij)
            s = mp.iv.mpf(0)
            for l in range(L_eval + 1):
                bl_sq = b_iv[l].real ** 2 + b_iv[l].imag ** 2
                s += (2 * l + 1) * bl_sq * P[l]
            s += gt_box
            G_iv[i][j] = s

    # Candidate MVDR weights (fixed exact rational witness weights evaluated strictly in 80-digit iv!)
    d_f = np.array([complex(float(z.real.mid), float(z.imag.mid)) for z in d_iv])
    G_f = np.array([[float(G_iv[i][j].mid) for j in range(N)] for i in range(N)])
    G_f = 0.5 * (G_f + G_f.T)
    target_wng = float(gamma0_f) * (1.0 + 1e-8)

    def w_of_mu(mu):
        v = np.linalg.solve(G_f + mu * np.eye(N), d_f)
        return v / np.vdot(v, d_f)
    w0 = w_of_mu(1e-12)
    if 1.0 / np.real(np.vdot(w0, w0)) >= target_wng:
        w_f = w0
    else:
        lo, hi = 0.0, 1.0
        while 1.0 / np.real(np.vdot(w_of_mu(hi), w_of_mu(hi))) < target_wng:
            hi *= 2.0
        for _ in range(100):
            mid_mu = 0.5 * (lo + hi)
            if 1.0 / np.real(np.vdot(w_of_mu(mid_mu), w_of_mu(mid_mu))) >= target_wng:
                hi = mid_mu
            else:
                lo = mid_mu
        w_f = w_of_mu(hi)

    w_q = [(Fraction(float(w_f[j].real)), Fraction(float(w_f[j].imag))) for j in range(N)]
    w_iv = [mp.iv.mpc(iv_frac(wr), iv_frac(wi)) for wr, wi in w_q]
    wd = mp.iv.mpc(0, 0)
    wnorm2 = mp.iv.mpf(0)
    for j in range(N):
        w_conj = mp.iv.mpc(w_iv[j].real, -w_iv[j].imag)
        wd += w_conj * d_iv[j]
        wnorm2 += w_iv[j].real ** 2 + w_iv[j].imag ** 2
    wd_sq = wd.real ** 2 + wd.imag ** 2
    wGw = mp.iv.mpf(0)
    for i in range(N):
        wi_conj = mp.iv.mpc(w_iv[i].real, -w_iv[i].imag)
        for j in range(N):
            prod = wi_conj * w_iv[j]
            wGw += prod.real * G_iv[i][j]

    # Strict positivity guards BEFORE division/log!
    wnorm2_lo, _ = iv_endpoints_exact_frac(wnorm2)
    wGw_lo, _ = iv_endpoints_exact_frac(wGw)
    wd_sq_lo, _ = iv_endpoints_exact_frac(wd_sq)
    require(wnorm2_lo > 0 and wGw_lo > 0 and wd_sq_lo > 0, "Non-positive quadratic form lower bound")

    wng_iv = wd_sq / wnorm2
    df_iv = wd_sq / wGw
    wng_lo, _ = iv_endpoints_exact_frac(wng_iv)
    require(wng_lo >= gamma0_f, f"WNG lower bound failed: {fmt_dec_floor(wng_lo,8)} < {gamma0_f}")
    df_lo, df_hi = iv_endpoints_exact_frac(df_iv)
    di_lo, di_hi = iv_db_bounds(df_iv)
    return df_lo, df_hi, di_lo, di_hi, wng_lo, w_q

def verify_physical_endfire_advantages(lean_df_ubs):
    print("=== 2. 80-DIGIT MP-IV VALIDATED PHYSICAL ENDFIRE ATTAINMENT & THRESHOLD ASSERTIONS ===")
    th_s = "0.523581"  # 29.9990 deg < pi/6 strictly
    th_iv = mp.iv.mpf(th_s)
    s_th, c_th = mp.iv.sin(th_iv), mp.iv.cos(th_iv)

    # Exact symmetry for 2-mic azimuthally opposite witness: (+sin(th), 0, cos(th)) and (-sin(th), 0, cos(th))!
    pts2 = [(s_th, mp.iv.mpf(0), c_th), (-s_th, mp.iv.mpf(0), c_th)]
    df_lo2, df_hi2, di_lo2, di_hi2, wng_lo2, w_q2 = eval_physical_array_iv(pts2, Fraction(1), "open", (1, 0, 0), Fraction(1))

    # Full exact-Q verification + immutable regime check on 2-mic comparator!
    df_2_q = verify_cert_readonly("certs_exact_q/end_open_30_ka1_N2_g1.json", run_mc=False,
                                  expected_regime=EXPECTED_CERT_MANIFEST["end_open_30_ka1_N2_g1.json"])
    _, di_2_q_hi = iv_db_bounds(iv_frac(df_2_q))
    _, di_2_lean_hi = iv_db_bounds(iv_frac(lean_df_ubs["hearing_aid_endfire_bte_30_open"]))
    gap_2_q = di_2_q_hi - di_lo2
    gap_2_lean = di_2_lean_hi - di_lo2
    gap_2_pct_hi = (df_2_q / df_lo2 - Fraction(1)) * 100
    require(df_2_q >= df_lo2 and gap_2_q >= 0 and gap_2_lean >= 0 and gap_2_pct_hi >= 0, "Invalid negative 2-mic optimality gap")
    require(di_lo2 >= Fraction(534717, 100000), "2-mic validated DI < 5.34717 dB")
    require(gap_2_q <= Fraction(11, 10000), f"2-mic exact-Q gap > 0.0011 dB: {fmt_dec_ceil(gap_2_q,6)}")
    require(gap_2_pct_hi <= Fraction(25, 1000), f"2-mic exact-Q pct gap > 0.025%: {fmt_dec_ceil(gap_2_pct_hi,6)}")
    require(gap_2_lean <= Fraction(15, 10000), f"2-mic Lean gap > 0.0015 dB: {fmt_dec_ceil(gap_2_lean,6)}")
    print(f"  [PASS] 2-Mic 30 deg Open Endfire (exact symmetry): DI >= {fmt_dec_floor(di_lo2,6)} dB (<= {fmt_dec_ceil(di_hi2,6)}) | "
          f"gap_Q <= {fmt_dec_ceil(gap_2_q,6)} dB ({fmt_dec_ceil(gap_2_pct_hi,4)}%) | gap_Lean <= {fmt_dec_ceil(gap_2_lean,6)} dB | WNG >= {fmt_dec_floor(wng_lo2,8)}")

    configs = [
        ("open", "certs_exact_q/open_30_ka1_N4_g1.json", lean_df_ubs["hearing_aid_broadside_30_open"],
         ["0.208149", "2.083246", "3.349741", "5.224838"],
         Fraction(60549, 10000), Fraction(47341, 10000), Fraction(47339, 10000)),
        ("rigid", "certs_exact_q/rigid_30_ka1_N4_g1.json", lean_df_ubs["hearing_aid_broadside_30_rigid"],
         ["0.000000", "1.538992", "3.141593", "4.744198"],
         Fraction(69384, 10000), Fraction(26288, 10000), Fraction(26286, 10000)),
    ]
    results = {
        "mpmath_version": mp.__version__,
        "precision_dps": 80,
        "endfire_2mic_open": {
            "theta_rad": th_s, "exact_symmetry": True,
            "df_lo_dec": fmt_dec_floor(df_lo2, 8), "df_hi_dec": fmt_dec_ceil(df_hi2, 8),
            "di_lo_dec": fmt_dec_floor(di_lo2, 6), "di_hi_dec": fmt_dec_ceil(di_hi2, 6),
            "gap_vs_q_ceil_dec": fmt_dec_ceil(gap_2_q, 6),
            "gap_vs_q_pct_ceil_dec": fmt_dec_ceil(gap_2_pct_hi, 4),
            "gap_vs_lean_ceil_dec": fmt_dec_ceil(gap_2_lean, 6),
            "wng_lo_dec": fmt_dec_floor(wng_lo2, 8),
            "weights_q": [[[wr.numerator, wr.denominator], [wi.numerator, wi.denominator]] for wr, wi in w_q2],
        }
    }
    for mode, broad_json, lean_broad_ub, phi_strs, req_di, req_adv_q, req_adv_lean in configs:
        pts4 = [(s_th * mp.iv.cos(mp.iv.mpf(ps)), s_th * mp.iv.sin(mp.iv.mpf(ps)), c_th) for ps in phi_strs]
        df_lo, df_hi, di_lo, di_hi, wng_lo, w_q = eval_physical_array_iv(pts4, Fraction(1), mode, (1, 0, 0), Fraction(1))
        df_broad_q = verify_cert_readonly(broad_json, run_mc=False,
                                          expected_regime=EXPECTED_CERT_MANIFEST[os.path.basename(broad_json)])
        _, di_broad_q_hi = iv_db_bounds(iv_frac(df_broad_q))
        _, di_broad_lean_hi = iv_db_bounds(iv_frac(lean_broad_ub))
        adv_q = di_lo - di_broad_q_hi
        adv_lean = di_lo - di_broad_lean_hi

        # Explicit exact-rational acceptance assertions for EVERY published threshold!
        require(di_lo >= req_di, f"{mode} 4-mic DI below threshold: {fmt_dec_floor(di_lo,6)}")
        require(adv_q >= req_adv_q, f"{mode} adv vs Q below threshold: {fmt_dec_floor(adv_q,6)}")
        require(adv_lean >= req_adv_lean, f"{mode} adv vs Lean below threshold: {fmt_dec_floor(adv_lean,6)}")

        results[mode] = {
            "theta_rad": th_s, "phis_rad": phi_strs,
            "di_endfire_lo_dec": fmt_dec_floor(di_lo, 6),
            "di_endfire_hi_dec": fmt_dec_ceil(di_hi, 6),
            "wng_lo_dec": fmt_dec_floor(wng_lo, 8),
            "di_broadside_ceil_q_hi_dec": fmt_dec_ceil(di_broad_q_hi, 6),
            "di_broadside_ceil_lean_hi_dec": fmt_dec_ceil(di_broad_lean_hi, 6),
            "provable_advantage_vs_q_lo_dec": fmt_dec_floor(adv_q, 6),
            "provable_advantage_vs_lean_lo_dec": fmt_dec_floor(adv_lean, 6),
            "weights_q": [[[wr.numerator, wr.denominator], [wi.numerator, wi.denominator]] for wr, wi in w_q],
        }
        print(f"  [PASS] 4-Mic 30 deg {mode:5s} Endfire: DI >= {fmt_dec_floor(di_lo,6)} dB | "
              f"Broadside ceil (Q/Lean) <= {fmt_dec_ceil(di_broad_q_hi,6)}/{fmt_dec_ceil(di_broad_lean_hi,6)} dB | "
              f"PROVABLE ADV >= +{fmt_dec_floor(adv_q,6)} dB (vs Lean: +{fmt_dec_floor(adv_lean,6)} dB) [THRESHOLDS PASSED]")
    rendered = json.dumps(results, indent=2)
    out_path = "validated_endfire_advantages.json"
    if os.path.exists(out_path) and open(out_path).read() == rendered:
        print("Verified validated_endfire_advantages.json matches byte-for-byte OK!")
    else:
        try:
            with open(out_path, "w") as f:
                f.write(rendered)
            print("Saved validated_endfire_advantages.json (directed decimal + rational weights) OK!")
        except OSError as exc:
            raise RuntimeError(f"VERIFICATION FAILED: {out_path} differs from freshly computed output and filesystem is read-only: {exc}")

if __name__ == "__main__":
    lean_ubs = verify_lean_provenance()
    verify_physical_endfire_advantages(lean_ubs)
