# Geometry-Independent Spherical-Cap Acoustic Beamforming Ceilings (Lean 4)

**Author:** Anders Houlberg ([ORCID 0009-0001-5943-3957](https://orcid.org/0009-0001-5943-3957), Ainders Math Lab, Copenhagen)  
**Release:** `v1.0.0` (22 December 2026)  
**Paper:** [`paper/spherical_cap_beamforming_ceiling.pdf`](paper/spherical_cap_beamforming_ceiling.pdf)

This repository contains the complete, formally verified **Pure Lean 4 (`v4.36.0` + Mathlib)** proof modules, 27 exact-rational (`Q`) Matrix-Lukács / Matrix-Putinar SOS certificates, read-only 80-digit outward-rounded interval-arithmetic (`mpmath.iv`) verifiers, deterministic LaTeX/Tectonic manuscript, and cryptographic SHA-256 manifest establishing the **first geometry-independent Directivity-vs-White-Noise-Gain (WNG) upper bounds** on spherical-cap acoustic arrays $S^2(\theta_0)$ across open (free-field) and rigid-baffle (head-shadow) spheres.

---

## Headline Verified Acoustic Design Laws

| Acoustic Regime | Exact-$\mathbb{Q}$ Ceiling (up) | Lean `v4.36.0` Ceiling (up) | Validated / Best Physical Attainment (dn) | Certified Gap / Design Law |
| :--- | :---: | :---: | :---: | :--- |
| **Open 2-Mic $30^\circ$ Endfire** ($ka=1, \gamma_0=1$) | $\le 5.3483\text{ dB}$ | `17133 / 5000` ($\le 5.3487\text{ dB}$) | $\ge 5.347171\text{ dB}$ (80-digit `mp.iv`, $\mathrm{WNG} \ge 1$) | **Near-exact global optimality:** gap $\le 0.0011\text{ dB}$ ($0.025\%$) vs Exact-$\mathbb{Q}$; $\le 0.0015\text{ dB}$ vs Lean 4 |
| **Open 4-Mic $30^\circ$ Endfire vs Broadside** ($ka=1, \gamma_0=1$) | Broadside $\le 1.3208\text{ dB}$ | Broadside `2711 / 2000` ($\le 1.3210\text{ dB}$) | Endfire $\ge 6.054964\text{ dB}$ (80-digit `mp.iv`, $\mathrm{WNG} \ge 1$) | **Provable endfire advantage $\ge +4.73\text{ dB}$** ($\ge +4.7341\text{ dB}$ vs Exact-$\mathbb{Q}$, $\ge +4.7339\text{ dB}$ vs Lean 4) |
| **Rigid-Head 4-Mic $30^\circ$ Endfire vs Broadside** ($ka=1, \gamma_0=1$) | Broadside $\le 4.3097\text{ dB}$ | Broadside `1686 / 625` ($\le 4.3098\text{ dB}$) | Endfire $\ge 6.938446\text{ dB}$ (80-digit `mp.iv`, $\mathrm{WNG} \ge 1$) | **Provable endfire advantage $\ge +2.628\text{ dB}$** ($\ge +2.6288\text{ dB}$ vs Exact-$\mathbb{Q}$, $\ge +2.6286\text{ dB}$ vs Lean 4) |
| **Open 4-Mic $30^\circ$ Broadside Tightening** ($ka=2, \gamma_0=1$) | Cap $\le 3.5250\text{ dB}$ | — | Full-sphere Exact-$\mathbb{Q}$ $\le 12.0690\text{ dB}$ | **Tightens full-sphere bound by $8.54\text{ dB}$** ($7.15\times$ linear); beats classical $N^2 = 12.04\text{ dB}$ by $8.51\text{ dB}$ |
| **18-Driver Full-Sphere Loudspeaker** ($N=18, \gamma_0=4$) | Open $ka=1,2,4$: $\le 9.0083, 12.2051, 16.4446\text{ dB}$; Rigid $ka=2$: $\le 13.3947\text{ dB}$ | Open $ka=2$: `166187 / 10000` ($\le 12.2060\text{ dB}$) | Near-Tammes 18-pt packing ($49.42^\circ$ min sep) across 100 3D steering dirs | Mean isotropic steering loss: $0.78\text{ dB}$ (open $ka=1$), $0.35\text{ dB}$ (open $ka=2$), $0.91\text{ dB}$ (rigid $ka=2$), $3.89\text{ dB}$ (open $ka=4$) |

### Key Mathematical & Formalization Highlights
- **Universal Dual-Kernel Ceiling (Theorem 1) & Finite-Order Strong Duality (Proposition 1):** Geometry-independent upper bound over all $N$-sensor placements $\hat{r}_1,\dots,\hat{r}_N \in K \subseteq S^2$ and distortionless weights $w \in \mathbb{C}^N$ with $\|w\|_2^2 \le 1/\gamma_0$, proving finite-order strong duality with a Schur-complement moment relaxation over $\mathcal{P}(K)$ and exact $\kappa = N/\gamma_0$ invariance.
- **Five-Line Analytic Rigid-Sphere Spherical-Hankel Tail Bound (Theorem 2):** Zero-heuristic closed-form bound on $\sum_{\ell>L}(2\ell+1)|b_\ell^{\mathrm{rigid}}(ka)|$ via Rayleigh's positive-term identity (DLMF 10.49.18), complementing the open-sphere Bessel tail bound.
- **27 Archived Exact-$\mathbb{Q}$ Certificates:** 20 primary acoustic regimes + 6 full-sphere exact-$\mathbb{Q}$ comparators + 1 archived Lean 2D endfire instance, all with exact zero polynomial residual in $\mathbb{Q}[\xi]$ or $\mathbb{Q}[t_x,\xi]$, strict rational $LDL^\top$ positive definiteness (`72` Gram matrices, `1,767/1,767` positive rational pivots), 80-digit outward-rounded `mpmath.iv` modal enclosures, and `54,000/54,000` feasible Monte Carlo arrays (`0` violations).
- **Pure-Kernel Lean `v4.36.0` + Mathlib Formalization:** Four concrete flagship ceiling theorems (`flagship_df_ceiling_hearing_aid_broadside_30_open`, `flagship_df_ceiling_hearing_aid_broadside_30_rigid`, `flagship_df_ceiling_sphere18_fullsphere_open`, `flagship_df_ceiling_hearing_aid_endfire_bte_30_open`) invoking `dual_kernel_df_ceiling` directly via pure kernel `decide` (`0` errors, `0` warnings, `0` `sorry`, `0` `native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]` only across all 103 project declarations), conditional on explicit analytic hypotheses externally checked in 80-digit `mpmath.iv`.

---

## Independent Verification Commands

### 1. Cryptographic Manifest Check (`58/58` Frozen Artifacts)
```bash
shasum -a 256 -c SHA256SUMS.txt
```

### 2. Pure Lean 4 (`v4.36.0` + Mathlib) Kernel & Axiom Audit
```bash
cd lean
lake build SphericalCapBeamforming
lake build --no-build SphericalCapBeamforming
lake env lean AxiomAudit.lean
```

### 3. Read-Only Exact-$\mathbb{Q}$ & 80-Digit Interval Verifier (`27/27` Certificates, `54,000` MC Arrays)
```bash
python3 -O verify_all_certs_readonly.py
```

### 4. Lean-to-Physics Provenance & 80-Digit Physical Attainment Verifier
```bash
python3 -O verify_lean_provenance.py
```

### 5. Deterministic Paper PDF Build (Tectonic)
```bash
cd paper
TZ=UTC SOURCE_DATE_EPOCH=1700000000 tectonic spherical_cap_beamforming_ceiling.tex
shasum -a 256 spherical_cap_beamforming_ceiling.pdf
# Expected: 240a7902296458d13bf10bdad7c4d0dc0acdfc6b08153df1a73d77f542dcfa18
```

---

## Repository Layout

- `lean/` — Complete Lean `v4.36.0` + Mathlib formalization (`Core.lean`, `QInt.lean`, `PolyKernel.lean`, `KernelVerifier.lean`, `EndToEnd.lean`, `FlagshipCerts.lean`, `SphericalCapBeamforming.lean`, `AxiomAudit.lean`, `axiom_audit.txt`, `lakefile.toml`, `lake-manifest.json`, `lean-toolchain`; zero `.lake/`).
- `certs_exact_q/` — All 27 exact-$\mathbb{Q}$ JSON certificates (`20` primary regimes, `6` full-sphere comparators, `1` Lean 2D endfire instance) plus `benchmark_table.json`, `lean_flagships.json`, `plot_data.json`, and `summary.json`.
- `paper/` — Deterministic Tectonic LaTeX source (`spherical_cap_beamforming_ceiling.tex`) and frozen compiled PDF (`spherical_cap_beamforming_ceiling.pdf`).
- `verify_all_certs_readonly.py`, `verify_lean_provenance.py`, `validated_bessel_iv.py` — Independent read-only exact-$\mathbb{Q}$ / 80-digit `mpmath.iv` certificate and Lean-to-physics provenance verifiers.
- `certify_exact_q.py`, `certify_endfire_2d.py`, `certify_extra_and_verify.py`, `gen_lean_flagships.py`, `benchmark_physical.py`, `pareto_sweep.py`, `probe_*.py` — Certificate generators, physical benchmarks, and Pareto sweep scripts.
- `validated_endfire_advantages.json` — 80-digit interval-validated physical attainment and provable endfire-over-broadside advantage witness record.
- `SHA256SUMS.txt` — Cryptographic SHA-256 manifest of all 58 frozen release artifacts.

---

## Licensing

- **Repository, Software, Scripts, Exact-$\mathbb{Q}$ Witness Data, and Lean 4 Formalization:** [MIT License](LICENSE) (Copyright © 2026 Anders Houlberg).
- **Manuscript Text & Tables (`paper/spherical_cap_beamforming_ceiling.pdf`, `paper/spherical_cap_beamforming_ceiling.tex`):** CC BY 4.0.

## AI-Assisted Research & Verification Disclosure

This work was conducted by **Anders Houlberg** (Research Lead, Ainders Math Lab, Copenhagen, Denmark) using Ainders Math Lab's AI-assisted mathematical research and formal-verification workflow, covering literature analysis, search-heuristic engineering, formalization, code synthesis, and independent multi-model adversarial review. Every mathematical claim and certificate in this repository is independently machine-checked by formal proof kernels and/or deterministic external verifiers, and the human author takes full responsibility for the release.
