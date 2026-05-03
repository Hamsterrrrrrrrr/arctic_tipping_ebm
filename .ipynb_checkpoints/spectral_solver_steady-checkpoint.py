import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

def legendre_P(n_max, x):
    x = np.atleast_1d(np.asarray(x, dtype=float))
    P = np.zeros((n_max + 1, len(x)))
    P[0, :] = 1.0
    if n_max >= 1:
        P[1, :] = x
    for n in range(1, n_max):
        P[n + 1, :] = ((2 * n + 1) * x * P[n, :] - n * P[n - 1, :]) / (n + 1)
    return P

def gauss_legendre_ab(a, b, N_q):
    xi, w = leggauss(N_q)
    x_nodes = 0.5 * (b - a) * (xi + 1) + a
    w_nodes = 0.5 * (b - a) * w
    return x_nodes, w_nodes

def eval_modes(T_modes, even_modes, x_pt, N):
    P_all = legendre_P(N, np.array([x_pt]))
    return sum(T_modes[i] * P_all[m, 0] for i, m in enumerate(even_modes))

def default_params():
    """
    Parameters following Beer et al. (2023)
    """

    S0 = 420.0  
    S2_B = 240.0
    a0_B = 0.3  
    a2_B = 0.1

    S_eff = S0 - S2_B / 3.0                  
    S2_L = -2 * S2_B / (3 * S_eff)        

    a0_L = 1 - a0_B - a2_B / 3.0             
    a2_L = -2 * a2_B / 3.0             

    b0 = 0.38

    return dict(
        Q_bar=S_eff, S2=S2_L, A=192.0, B=2.1,
        a0=a0_L, a2=a2_L, b0=b0,
        Ds=0.5, Dd=0.15,
        k_free=5.0, k_cov=2.0,
        Tf_o=-2.0, Tf_a=-4.0,
        sai_magnitude=0.0, sai_pattern='polar',
        N=100, N_q=200,
    )


def alt_params():
    """Beer et al. alternative parameters."""
    p = default_params()
    p.update(Ds=0.1, Dd=0.5, k_cov=1.0, A=177.0)
    return p


def albedo_only_params(k_uniform=2.0):
    """Case 2: albedo feedback only, k constant."""
    p = default_params()
    p['k_free'] = k_uniform
    p['k_cov'] = k_uniform
    return p

    
def Delta_Tf(params):
    """Temperature gap: Tf_a - Tf_o."""
    return params['Tf_a'] - params['Tf_o']


def insolation(x, S2):
    P2 = 0.5 * (3 * x**2 - 1)
    return 1.0 + S2 * P2


def sai_dimming(x, pattern='polar', magnitude=0.0):
    """
    SAI as constant dimming in a latitude band.
    """
    x = np.atleast_1d(x)
    dimming = np.zeros_like(x)
    
    if pattern == 'polar':
        dimming[x >= np.sin(np.radians(60))] = magnitude
    elif pattern == 'tropical':
        dimming[x <= np.sin(np.radians(30))] = magnitude
    elif pattern == 'midlat':
        mask = (x >= np.sin(np.radians(30))) & (x <= np.sin(np.radians(60)))
        dimming[mask] = magnitude
    elif pattern == 'uniform':
        dimming[:] = magnitude
    else:
        raise ValueError(f"Unknown SAI pattern: {pattern}")
    
    return dimming


# Coupling Matrix I(x_o)
def compute_coupling_matrix(x_o, params):
    """
    I[i,j] = (2m+1) int_0^{x_o} P_n(x) P_m(x) dx.
    """
    N, N_q = params['N'], params['N_q']
    even_modes = np.arange(0, N + 1, 2)
    n_modes = len(even_modes)

    if x_o <= 0:
        return np.zeros((n_modes, n_modes)), even_modes
    if x_o >= 1:
        return np.eye(n_modes), even_modes

    x_nodes, w_nodes = gauss_legendre_ab(0, x_o, N_q)
    P_all = legendre_P(N, x_nodes)
    P_even = P_all[even_modes, :]

    prefactors = (2 * even_modes + 1).astype(float)
    weighted_P = P_even * w_nodes[np.newaxis, :] * prefactors[:, np.newaxis]
    I_mat = weighted_P @ P_even.T

    return I_mat, even_modes


# Absorbed Shortwave L_m(x_a)
def compute_Lm(x_a, params, S_hat_func=None):
    """
    L_m(x_a) = (2m+1) int_0^1 S_hat(x) a(x,x_a) P_m(x) dx.
    Albedo jumps at x_a. If x_a >= 1, no jump (smooth absorption everywhere).
    """
    N, N_q = params['N'], params['N_q']
    S2 = params['S2']
    a0, a2, b0 = params['a0'], params['a2'], params['b0']

    even_modes = np.arange(0, N + 1, 2)
    n_modes = len(even_modes)
    prefactors = (2 * even_modes + 1).astype(float)

    if S_hat_func is None:
        magnitude = params.get('sai_magnitude', 0.0)
        pattern = params['sai_pattern']
        def S_hat_func(x):
            S = insolation(x, S2)
            dim = sai_dimming(x, pattern, magnitude)
            return S - dim / params['Q_bar']

    Lm = np.zeros(n_modes)

    # Ice-free region 
    if x_a > 0:
        x_upper = min(x_a, 1.0)
        x1, w1 = gauss_legendre_ab(0, x_upper, N_q)
        P1 = legendre_P(N, x1)
        integrand1 = S_hat_func(x1) * (a0 + a2 * 0.5 * (3 * x1**2 - 1))
        for i, m in enumerate(even_modes):
            Lm[i] += prefactors[i] * np.sum(w1 * integrand1 * P1[m, :])

    # Ice-covered region 
    if x_a < 1:
        x2, w2 = gauss_legendre_ab(x_a, 1, N_q)
        P2 = legendre_P(N, x2)
        integrand2 = b0 * S_hat_func(x2)
        for i, m in enumerate(even_modes):
            Lm[i] += prefactors[i] * np.sum(w2 * integrand2 * P2[m, :])

    return Lm


# Block System Assembly and Solve
def assemble_and_solve(x_o, x_a, params, F_val=0.0):
    N = params['N']
    A_olr, B = params['A'], params['B']
    Ds, Dd = params['Ds'], params['Dd']
    Q_bar = params['Q_bar']
    k_free, k_cov = params['k_free'], params['k_cov']
    dk = k_free - k_cov

    even_modes = np.arange(0, N + 1, 2)
    n_modes = len(even_modes)
    m_vals = even_modes.astype(float)

    I_mat, _ = compute_coupling_matrix(x_o, params)
    I_full = np.eye(n_modes)

    Bs = np.diag(B + m_vals * (m_vals + 1) * Ds)
    Bd = np.diag(m_vals * (m_vals + 1) * Dd + k_cov)

    Lm = compute_Lm(x_a, params)
    R = Q_bar * Lm
    R[0] += F_val - A_olr

    M = np.block([
        [Bs + k_free * I_mat, -(k_cov * I_full + dk * I_mat)],
        [-k_free * I_mat,      Bd + dk * I_mat]
    ])
    rhs = np.concatenate([R, np.zeros(n_modes)])

    sol = np.linalg.solve(M, rhs)
    return sol[:n_modes], sol[n_modes:], even_modes


def _F_from_iceline(x_o, x_a, x_eval, params, dTf_target=0.0):
    """
    Solve block system at (x_o, x_a) with F=0 and F=1,
    then use ice-line condition sum T_m P_m(x_eval) = dTf_target to get F.

    dTf_target = 0 for ocean threshold (Ts = Tf_o)
    dTf_target = Tf_a - Tf_o for albedo threshold (Ts = Tf_a)
    """
    N = params['N']
    even_modes = np.arange(0, N + 1, 2)

    T0, _, _ = assemble_and_solve(x_o, x_a, params, F_val=0.0)
    T1, _, _ = assemble_and_solve(x_o, x_a, params, F_val=1.0)
    TF = T1 - T0

    alpha = eval_modes(T0, even_modes, x_eval, N)
    beta = eval_modes(TF, even_modes, x_eval, N)

    if abs(beta) < 1e-15:
        return np.nan
    return -(alpha - dTf_target) / beta


# Case 1: Ocean feedback only 
def compute_F_ocean_only(xs, params):
    return _F_from_iceline(x_o=xs, x_a=1.0, x_eval=xs, params=params,
                           dTf_target=0.0)


# Case 2: Albedo feedback only 
def compute_F_albedo_only(xs, params):
    dTf = Delta_Tf(params)
    return _F_from_iceline(x_o=1.0, x_a=xs, x_eval=xs, params=params,
                           dTf_target=dTf)

# Case 3: Both feedbacks
def solve_at_xo(x_o, params, x_a_bracket=None):
    N = params['N']
    dTf = Delta_Tf(params)
    even_modes = np.arange(0, N + 1, 2)

    x_a_min = x_a_bracket[0] if x_a_bracket else x_o + 0.005
    x_a_max = x_a_bracket[1] if x_a_bracket else 0.999
    if x_a_min >= x_a_max:
        return None, None

    def get_F_and_residual(x_a):
        T0, _, _ = assemble_and_solve(x_o, x_a, params, F_val=0.0)
        T1, _, _ = assemble_and_solve(x_o, x_a, params, F_val=1.0)
        TF = T1 - T0

        alpha1 = eval_modes(T0, even_modes, x_o, N)
        beta1 = eval_modes(TF, even_modes, x_o, N)
        if abs(beta1) < 1e-15:
            return np.nan, np.nan

        F_val = -alpha1 / beta1
        T_total = T0 + TF * F_val
        G2 = eval_modes(T_total, even_modes, x_a, N)
        return F_val, G2 - dTf

    try:
        _, res_lo = get_F_and_residual(x_a_min)
        _, res_hi = get_F_and_residual(x_a_max)
    except Exception:
        return None, None

    if np.isnan(res_lo) or np.isnan(res_hi):
        return None, None

    if res_lo * res_hi > 0:
        x_a_scan = np.linspace(x_a_min, x_a_max, 50)
        res_scan = np.full(50, np.nan)
        for i, xa in enumerate(x_a_scan):
            try:
                _, res_scan[i] = get_F_and_residual(xa)
            except Exception:
                pass
        found = False
        for i in range(49):
            if np.isfinite(res_scan[i]) and np.isfinite(res_scan[i + 1]):
                if res_scan[i] * res_scan[i + 1] < 0:
                    x_a_min, x_a_max = x_a_scan[i], x_a_scan[i + 1]
                    found = True
                    break
        if not found:
            return None, None

    try:
        x_a_sol = brentq(lambda xa: get_F_and_residual(xa)[1],
                         x_a_min, x_a_max, xtol=1e-8, rtol=1e-8)
        F_sol, _ = get_F_and_residual(x_a_sol)
        return x_a_sol, F_sol
    except Exception:
        return None, None



def compute_F_single_threshold(xs, params):
    return _F_from_iceline(x_o=xs, x_a=xs, x_eval=xs, params=params,
                           dTf_target=0.0)


def sweep_clamponly(params, xs_array=None):
    if xs_array is None:
        xs_array = np.concatenate([
            np.linspace(0.01, 0.95, 100),
            np.linspace(0.95, 0.999, 200)
        ])
    N = params['N']
    Tf_o = params['Tf_o']
    Tf_a = params['Tf_a']
    even_modes = np.arange(0, N + 1, 2)

    F_arr = np.full(len(xs_array), np.nan)
    Ts_pole = np.full(len(xs_array), np.nan)
    Td_pole = np.full(len(xs_array), np.nan)
    valid = np.zeros(len(xs_array), dtype=bool)

    for i, xs in enumerate(xs_array):
        F_val = compute_F_ocean_only(xs, params)
        if np.isnan(F_val):
            continue
        F_arr[i] = F_val
        T, V, em = assemble_and_solve(xs, 1.0, params, F_val=F_val)
        Ts_p = Tf_o + eval_modes(T, em, 1.0, N)
        Td_p = Tf_o + eval_modes(V, em, 1.0, N)
        Ts_pole[i] = Ts_p
        Td_pole[i] = Td_p
        valid[i] = Ts_p > Tf_a

    return xs_array, F_arr, Ts_pole, Td_pole, valid


def sweep_icefree(params, F_array=None):
    if F_array is None:
        F_array = np.linspace(-2, 12, 300)
    N = params['N']
    Tf_o = params['Tf_o']
    even_modes = np.arange(0, N + 1, 2)

    Ts_pole = np.full(len(F_array), np.nan)
    Td_pole = np.full(len(F_array), np.nan)
    valid = np.zeros(len(F_array), dtype=bool)

    for i, F_val in enumerate(F_array):
        T, V, em = assemble_and_solve(1.0, 1.0, params, F_val=F_val)
        Ts_p = Tf_o + eval_modes(T, em, 1.0, N)
        Td_p = Tf_o + eval_modes(V, em, 1.0, N)
        Ts_pole[i] = Ts_p
        Td_pole[i] = Td_p
        # Valid if pole is warmer than Tf_o (truly ice-free)
        valid[i] = Ts_p > Tf_o

    return F_array, Ts_pole, Td_pole, valid



# Sweeps
def sweep_ocean_only(params, xs_array=None):
    """Case 1: Sweep xs for ocean-only feedback (x_a=1, no albedo jump)."""
    if xs_array is None:
        xs_array = np.linspace(0.01, 0.99, 300)
    F_arr = np.array([compute_F_ocean_only(xs, params) for xs in xs_array])
    return xs_array, F_arr


def sweep_albedo_only(params, xs_array=None):
    """Case 2: Sweep xs for albedo-only feedback (k uniform, no ocean jump)."""
    if xs_array is None:
        xs_array = np.linspace(0.01, 0.99, 300)
    F_arr = np.array([compute_F_albedo_only(xs, params) for xs in xs_array])
    return xs_array, F_arr


def sweep_single_threshold(params, xs_array=None):
    """Legacy: both feedbacks at same threshold."""
    if xs_array is None:
        xs_array = np.linspace(0.01, 0.99, 300)
    F_arr = np.array([compute_F_single_threshold(xs, params) for xs in xs_array])
    return xs_array, F_arr


def sweep_two_threshold(params, x_o_array=None):
    """Case 3: Sweep x_o and solve for (x_a, F) at each point."""
    if x_o_array is None:
        x_o_array = np.linspace(0.02, 0.95, 200)

    n_pts = len(x_o_array)
    x_a_arr = np.full(n_pts, np.nan)
    F_arr = np.full(n_pts, np.nan)
    valid = np.zeros(n_pts, dtype=bool)
    x_a_prev = None

    for i, x_o in enumerate(x_o_array):
        if x_a_prev is not None and np.isfinite(x_a_prev):
            bracket = (max(x_o + 0.005, x_a_prev - 0.1),
                       min(0.999, x_a_prev + 0.1))
        else:
            bracket = None

        x_a_sol, F_sol = solve_at_xo(x_o, params, bracket)

        if x_a_sol is not None and np.isfinite(x_a_sol) and np.isfinite(F_sol):
            x_a_arr[i] = x_a_sol
            F_arr[i] = F_sol
            valid[i] = True
            x_a_prev = x_a_sol

    return x_o_array, x_a_arr, F_arr, valid


def reconstruct_temperature(T_modes, even_modes, x_eval, Tf):
    """T(x) = Tf + sum T_m P_m(x)."""
    P_all = legendre_P(even_modes[-1], x_eval)
    T = Tf * np.ones_like(x_eval)
    for i, m in enumerate(even_modes):
        T += T_modes[i] * P_all[m, :]
    return T



# Bifurcation Analysis
def find_bifurcations(xs_arr, F_arr):
    """Find turning points where dF/dxs changes sign."""
    dF = np.diff(F_arr)
    sign_changes = np.where(dF[:-1] * dF[1:] < 0)[0]
    return [(xs_arr[i + 1], F_arr[i + 1]) for i in sign_changes]


def hysteresis_width(xs_arr, F_arr):
    """Delta F between outermost bifurcation points."""
    bifs = find_bifurcations(xs_arr, F_arr)
    if len(bifs) >= 2:
        F_vals = [b[1] for b in bifs]
        return max(F_vals) - min(F_vals), bifs
    return 0.0, bifs


# SRM Analysis
def _SRM_from_iceline(x_o, x_a, x_eval, params, F_fixed, dTf_target=0.0):
    """
    Solve for SAI magnitude at fixed F using ice-line condition.
    Solve block system with SRM=0 and SRM=1, then use linearity.
    """
    N = params['N']
    even_modes = np.arange(0, N + 1, 2)

    # Save original SAI magnitude
    orig_mag = params.get('sai_magnitude', 0.0)

    # Solve with SRM=0
    params['sai_magnitude'] = 0.0
    T0, _, _ = assemble_and_solve(x_o, x_a, params, F_val=F_fixed)

    # Solve with SRM=1
    params['sai_magnitude'] = 1.0
    T1, _, _ = assemble_and_solve(x_o, x_a, params, F_val=F_fixed)

    # Restore
    params['sai_magnitude'] = orig_mag

    TS = T1 - T0  # response to unit SRM

    alpha = eval_modes(T0, even_modes, x_eval, N)
    beta = eval_modes(TS, even_modes, x_eval, N)

    if abs(beta) < 1e-15:
        return np.nan
    return -(alpha - dTf_target) / beta


def compute_SRM_albedo_only(xs, params, F_fixed):
    """Case 2 with SRM: sweep x_a, solve for SRM at fixed F."""
    dTf = Delta_Tf(params)
    return _SRM_from_iceline(x_o=1.0, x_a=xs, x_eval=xs, params=params,
                              F_fixed=F_fixed, dTf_target=dTf)


def compute_SRM_ocean_only(xs, params, F_fixed):
    """Case 1 with SRM: sweep x_o, solve for SRM at fixed F."""
    return _SRM_from_iceline(x_o=xs, x_a=1.0, x_eval=xs, params=params,
                              F_fixed=F_fixed, dTf_target=0.0)


def sweep_SRM_ocean_only(params, F_fixed, xs_array=None):
    """Sweep xs for ocean-only, solving for SRM at fixed F."""
    if xs_array is None:
        xs_array = np.linspace(0.01, 0.99, 300)
    SRM_arr = np.array([compute_SRM_ocean_only(xs, params, F_fixed)
                        for xs in xs_array])
    return xs_array, SRM_arr


def sweep_SRM_albedo_only(params, F_fixed, xs_array=None):
    """Sweep xs for albedo-only, solving for SRM at fixed F."""
    if xs_array is None:
        xs_array = np.linspace(0.01, 0.99, 300)
    SRM_arr = np.array([compute_SRM_albedo_only(xs, params, F_fixed)
                        for xs in xs_array])
    return xs_array, SRM_arr


def sweep_SRM_two_threshold(params, F_fixed, x_o_array=None):
    """Sweep x_o for both feedbacks, solving for (x_a, SRM) at fixed F."""
    if x_o_array is None:
        x_o_array = np.linspace(0.02, 0.95, 200)

    N = params['N']
    dTf = Delta_Tf(params)
    even_modes = np.arange(0, N + 1, 2)

    n_pts = len(x_o_array)
    x_a_arr = np.full(n_pts, np.nan)
    SRM_arr = np.full(n_pts, np.nan)
    valid = np.zeros(n_pts, dtype=bool)
    x_a_prev = None

    for i, x_o in enumerate(x_o_array):
        x_a_min = x_a_prev - 0.1 if x_a_prev is not None and np.isfinite(x_a_prev) else x_o + 0.005
        x_a_max = x_a_prev + 0.1 if x_a_prev is not None and np.isfinite(x_a_prev) else 0.999
        x_a_min = max(x_o + 0.005, x_a_min)
        x_a_max = min(0.999, x_a_max)
        if x_a_min >= x_a_max:
            continue

        orig_mag = params.get('sai_magnitude', 0.0)

        def get_SRM_and_residual(x_a):
            params['sai_magnitude'] = 0.0
            T0, _, _ = assemble_and_solve(x_o, x_a, params, F_val=F_fixed)
            params['sai_magnitude'] = 1.0
            T1, _, _ = assemble_and_solve(x_o, x_a, params, F_val=F_fixed)
            params['sai_magnitude'] = orig_mag
            TS = T1 - T0

            alpha1 = eval_modes(T0, even_modes, x_o, N)
            beta1 = eval_modes(TS, even_modes, x_o, N)
            if abs(beta1) < 1e-15:
                return np.nan, np.nan

            SRM_val = -alpha1 / beta1
            T_total = T0 + TS * SRM_val
            G2 = eval_modes(T_total, even_modes, x_a, N)
            return SRM_val, G2 - dTf

        try:
            _, res_lo = get_SRM_and_residual(x_a_min)
            _, res_hi = get_SRM_and_residual(x_a_max)
        except Exception:
            continue

        if np.isnan(res_lo) or np.isnan(res_hi):
            continue

        if res_lo * res_hi > 0:
            x_a_scan = np.linspace(x_a_min, x_a_max, 50)
            res_scan = np.full(50, np.nan)
            for j, xa in enumerate(x_a_scan):
                try:
                    _, res_scan[j] = get_SRM_and_residual(xa)
                except Exception:
                    pass
            found = False
            for j in range(49):
                if np.isfinite(res_scan[j]) and np.isfinite(res_scan[j + 1]):
                    if res_scan[j] * res_scan[j + 1] < 0:
                        x_a_min, x_a_max = x_a_scan[j], x_a_scan[j + 1]
                        found = True
                        break
            if not found:
                continue

        try:
            x_a_sol = brentq(lambda xa: get_SRM_and_residual(xa)[1],
                             x_a_min, x_a_max, xtol=1e-8, rtol=1e-8)
            SRM_sol, _ = get_SRM_and_residual(x_a_sol)
            x_a_arr[i] = x_a_sol
            SRM_arr[i] = SRM_sol
            valid[i] = True
            x_a_prev = x_a_sol
        except Exception:
            continue

    return x_o_array, x_a_arr, SRM_arr, valid