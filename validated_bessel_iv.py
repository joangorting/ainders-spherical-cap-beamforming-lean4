"""
True Outward-Rounded 80-Digit Interval-Arithmetic (mpmath.iv) Spherical Bessel &
Rigid-Sphere Modal Enclosures, with EXACT binary-mantissa conversion from mp.iv
endpoints to Python Fraction (ZERO nearest-rounding loss!).
"""
import math
from fractions import Fraction
import mpmath as mp

mp.mp.dps = 80
mp.iv.dps = 80

def _mpf_tuple_to_exact_fraction(t):
    """Convert a FINITE mpmath internal mpf tuple (sign, man, exp, bc) to an EXACT Fraction.
    Explicitly rejects inf, -inf, and nan (which also have man == 0 in mpmath.libmp)!"""
    if t in (mp.libmp.finf, mp.libmp.fninf, mp.libmp.fnan) or t[3] < 0:
        raise RuntimeError(f"Non-finite mpmath interval endpoint encountered: {t}")
    sign, man, exp, _bc = t
    if man == 0:
        if exp != 0:
            raise RuntimeError(f"Unexpected special mpf tuple: {t}")
        return Fraction(0)
    if not isinstance(exp, int):
        raise RuntimeError(f"Non-integer mpf exponent: {t}")
    if exp >= 0:
        val = Fraction(int(man) << int(exp), 1)
    else:
        val = Fraction(int(man), 1 << (-int(exp)))
    return -val if sign else val

def iv_endpoints_exact_frac(iv_x):
    """Return exact ordered finite (lo_frac, hi_frac) of an mp.iv.mpf with ZERO rounding loss."""
    lo_t, hi_t = iv_x._mpi_
    lo_f = _mpf_tuple_to_exact_fraction(lo_t)
    hi_f = _mpf_tuple_to_exact_fraction(hi_t)
    if not (lo_f <= hi_f):
        raise RuntimeError(f"Unordered interval endpoints: {lo_f} > {hi_f}")
    return lo_f, hi_f

def iv_frac(q: Fraction):
    mp.mp.dps = 80
    mp.iv.dps = 80
    return mp.iv.mpf(q.numerator) / mp.iv.mpf(q.denominator)

def iv_spherical_jn_yn(l: int, x_iv):
    """
    Outward-rounded 80-digit mpmath.iv enclosures for j_l(x), y_l(x), and h_l^{(2)}(x)
    via exact finite Hankel polynomials (DLMF 10.49.1 / 10.49.6) plus outward iv sin/cos.
    """
    mp.mp.dps = 80
    mp.iv.dps = 80
    sx = mp.iv.sin(x_iv)
    cx = mp.iv.cos(x_iv)
    inv_x = mp.iv.mpf(1) / x_iv

    P = mp.iv.mpf(0)
    Q = mp.iv.mpf(0)
    inv_2x = inv_x / 2
    for k in range(0, l + 1):
        coeff_num = math.factorial(l + k)
        coeff_den = math.factorial(k) * math.factorial(l - k)
        term = (mp.iv.mpf(coeff_num) / mp.iv.mpf(coeff_den)) * (inv_2x ** k)
        if k % 2 == 0:
            P = P + (term if (k // 2) % 2 == 0 else -term)
        else:
            Q = Q + (term if ((k - 1) // 2) % 2 == 0 else -term)

    rem = l % 4
    if rem == 0:
        sin_shift, cos_shift = sx, cx
    elif rem == 1:
        sin_shift, cos_shift = -cx, sx
    elif rem == 2:
        sin_shift, cos_shift = -sx, -cx
    else:
        sin_shift, cos_shift = cx, -sx

    jl = inv_x * (P * sin_shift + Q * cos_shift)
    yl = inv_x * (-P * cos_shift + Q * sin_shift)
    return jl, yl

def validated_modal_enclosures_iv(L: int, ka_frac: Fraction, mode: str = "open"):
    """
    Compute rigorous outward-rounded 80-digit mpmath.iv rational enclosures
    (b_R, b_I, b_err, eps_L) where |b_true_l - (b_R[l] + i*b_I[l])| <= b_err[l]
    holds strictly for all 0 <= l <= L, with ZERO nearest-rounding step!
    """
    mp.mp.dps = 80
    mp.iv.dps = 80
    if ka_frac <= 0:
        raise RuntimeError(f"ka must be positive, got {ka_frac}")
    if not (ka_frac < 2 * L + 3):
        raise RuntimeError(f"Analytic tail requires ka < 2L+3; got ka={ka_frac}, L={L}")
    x_iv = iv_frac(ka_frac)
    b_R, b_I, b_err = [], [], []
    DEN_MID = 10 ** 30
    DEN_RAD = 10 ** 30

    def box_to_ball(re_iv, im_iv):
        r_lo, r_hi = iv_endpoints_exact_frac(re_iv)
        i_lo, i_hi = iv_endpoints_exact_frac(im_iv)
        # Exact rational midpoint rounded to denominator DEN_MID
        r_mid_exact = (r_lo + r_hi) / 2
        i_mid_exact = (i_lo + i_hi) / 2
        r_mid = Fraction(int(round(r_mid_exact * DEN_MID)), DEN_MID)
        i_mid = Fraction(int(round(i_mid_exact * DEN_MID)), DEN_MID)
        # Strict outward L1 upper bound on complex radius: max(|r_lo-r_mid|, |r_hi-r_mid|) + max(|i_lo-i_mid|, |i_hi-i_mid|)
        rx = max(abs(r_lo - r_mid), abs(r_hi - r_mid))
        ry = max(abs(i_lo - i_mid), abs(i_hi - i_mid))
        rad_exact = rx + ry
        # Round radius strictly UP to denominator DEN_RAD
        rad_num = (rad_exact.numerator * DEN_RAD + rad_exact.denominator - 1) // rad_exact.denominator
        rad_up = Fraction(max(1, rad_num), DEN_RAD)
        if rad_up < rad_exact:
            raise RuntimeError("Outward radius rounding violation")
        return r_mid, i_mid, rad_up

    for l in range(L + 1):
        if mode == "open":
            jl, _ = iv_spherical_jn_yn(l, x_iv)
            r_mid, i_mid, rad_up = box_to_ball(jl, mp.iv.mpf(0))
            b_R.append(r_mid)
            b_I.append(i_mid)
            b_err.append(rad_up)
        elif mode == "rigid":
            jl, yl = iv_spherical_jn_yn(l, x_iv)
            if l == 0:
                jl1, yl1 = iv_spherical_jn_yn(1, x_iv)
                hr_p = -jl1
                hi_p = yl1
            else:
                jlm, ylm = iv_spherical_jn_yn(l - 1, x_iv)
                fac = mp.iv.mpf(l + 1) / x_iv
                hr_p = jlm - fac * jl
                hi_p = -ylm + fac * yl
            denom = (x_iv * x_iv) * (hr_p * hr_p + hi_p * hi_p)
            if denom.a <= 0:
                raise RuntimeError(f"Zero-containing denominator in rigid sphere at l={l}, ka={ka_frac}")
            re_iv = -hi_p / denom
            im_iv = -hr_p / denom
            r_mid, i_mid, rad_up = box_to_ball(re_iv, im_iv)
            b_R.append(r_mid)
            b_I.append(i_mid)
            b_err.append(rad_up)
        else:
            raise RuntimeError(f"Unknown mode: {mode}")

    odd_fact = 1
    for m in range(1, 2 * L + 2, 2):
        odd_fact *= m
    eps_open = (ka_frac ** (L + 1)) / (Fraction(odd_fact) * (Fraction(1) - ka_frac / Fraction(2 * L + 3)))
    if mode == "open":
        eps_L = eps_open
    else:
        alpha = Fraction(1) - Fraction(3, 2) * (ka_frac ** 2) / Fraction((L + 1) * (L + 2))
        if alpha <= 0:
            raise RuntimeError(f"Rigid Rayleigh tail requires alpha > 0, got {alpha}")
        eps_L = (Fraction(2) / alpha) * eps_open
    return b_R, b_I, b_err, eps_L
