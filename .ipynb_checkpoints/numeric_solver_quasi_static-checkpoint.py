import numpy as np


def make_grid(N_x=100):
    """Cell-centered grid on [0, 1] with N_x points."""
    dx = 1.0 / N_x
    x = (np.arange(N_x) + 0.5) * dx  
    return x, dx


def make_diffusion_matrix(x, dx):
    N_x = len(x)
    x_half = np.zeros(N_x + 1)
    x_half[0] = 0.0
    x_half[-1] = 1.0
    x_half[1:-1] = 0.5 * (x[:-1] + x[1:])

    coeff = (1.0 - x_half**2) / dx**2
    coeff[0] = 0.0 

    Lambda = np.zeros((N_x, N_x))
    for i in range(N_x):
        Lambda[i, i] = -(coeff[i] + coeff[i + 1])
        if i > 0:
            Lambda[i, i - 1] = coeff[i]
        if i < N_x - 1:
            Lambda[i, i + 1] = coeff[i + 1]

    return Lambda


# Default Parameters 
def default_params():
    """Follow Beer et al. (2023)."""
    
    S0 = 420.0; S2_B = 240.0
    a0_B = 0.3; a2_B = 0.1

    return dict(
        # Insolation 
        S0=S0, S2_B=S2_B,
        # Albedo 
        a0_B=a0_B, a2_B=a2_B,
        a_ice=1.0 - 0.38, 
        # OLR
        A=192.0, B=2.1,
        # Diffusion
        Ds=0.5, Dd=0.15,
        # Vertical mixing
        k_free=5.0, k_cov=2.0,
        # Thresholds
        Tf_o=-2.0, Tf_a=-4.0,
        # Heat capacities
        cs=6.53, cd=78.4,
        # SAI
        sai_magnitude=0.0, sai_pattern='polar',
        # Grid
        N_x=100,
    )


def alt_params():
    """Alternative parameters with hysteresis."""
    p = default_params()
    p.update(Ds=0.1, Dd=0.5, k_cov=1.0, A=177.0)
    return p


def compute_insolation(x, params):
    """S(x) = S0 - S2 * x^2."""
    return params['S0'] - params['S2_B'] * x**2


def sai_dimming(x, pattern='polar', magnitude=0.0):
    """SAI as constant dimming in a latitude band."""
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
    return dimming


def compute_nonlinear_coeffs(Ts, params, case='both'):
    """
    Evaluate albedo, k, K, T_SML at each grid point.
    case: 'ocean_only', 'albedo_only', 'both'
    """
    x = params['_x']
    Tf_o = params['Tf_o']
    Tf_a = params['Tf_a']
    k_free = params['k_free']
    k_cov = params['k_cov']
    a0_B = params['a0_B']
    a2_B = params['a2_B']
    a_ice = params['a_ice']

    N_x = len(Ts)

    # Albedo
    if case == 'ocean_only':
        # smooth albedo everywhere
        albedo = a0_B + a2_B * x**2
    else:
        # Albedo jumps at Tf_a
        albedo = np.where(Ts > Tf_a, a0_B + a2_B * x**2, a_ice)

    # Mixing coefficient k and coupling K
    if case == 'albedo_only':
        k = np.full(N_x, k_free)
        K = np.where(Ts > Tf_o, k_free, 0.0)
    else:
        k = np.where(Ts > Tf_o, k_free, k_cov)
        K = np.where(Ts > Tf_o, k, 0.0)

    return albedo, k, K


def step_implicit(Ts, Td, params, F_val, case='both'):
    """
    One implicit Euler step.
    """
    dt = params['_dt']
    cs = params['cs']
    cd = params['cd']
    Ds = params['Ds']
    Dd = params['Dd']
    A_olr = params['A']
    B = params['B']
    Tf_o = params['Tf_o']
    Lambda = params['_Lambda']
    I = params['_I']
    x = params['_x']

    N_x = len(Ts)

    albedo, k_vec, K_vec = compute_nonlinear_coeffs(Ts, params, case)
    magnitude = params.get('sai_magnitude', 0.0)
    pattern = params['sai_pattern']
    S = compute_insolation(x, params)
    dimming = sai_dimming(x, pattern, magnitude)
    S_eff = S - dimming
    C = (1.0 - albedo) * S_eff - A_olr + F_val
    us = Ts - Tf_o
    ud = Td - Tf_o

    # Matrices
    Ms = B * I - Ds * Lambda + np.diag(K_vec)
    Ns = np.diag(k_vec)
    Md = -Dd * Lambda + np.diag(k_vec)
    Nd = np.diag(K_vec)

    # Deep layer 
    A_d = I + (dt / cd) * Md
    A_d_inv = np.linalg.solve(A_d, I)  

    # Surface update matrix
    LHS = I + (dt / cs) * Ms - (dt**2 / (cs * cd)) * Ns @ A_d_inv @ Nd
    RHS = us + (dt / cs) * C + (dt / cs) * Ns @ A_d_inv @ ud

    us_new = np.linalg.solve(LHS, RHS)

    # Deep layer update
    ud_new = A_d_inv @ (ud + (dt / cd) * Nd @ us_new)

    Ts_new = us_new + Tf_o
    Td_new = ud_new + Tf_o

    return Ts_new, Td_new


def setup_params(params, dt=1.0):
    p = params.copy()
    x, dx = make_grid(p['N_x'])
    Lambda = make_diffusion_matrix(x, dx)
    p['_x'] = x
    p['_dx'] = dx
    p['_Lambda'] = Lambda
    p['_I'] = np.eye(len(x))
    p['_dt'] = dt
    return p


def initialize(params, Ts_init=None, Td_init=None):
    """
    Initialize temperature fields.
    """
    x = params['_x']
    Tf_o = params['Tf_o']

    if Ts_init is None:
        Ts = 25.0 * (1 - x) + Tf_o * x
    else:
        Ts = Ts_init.copy()

    if Td_init is None:
        Td = 15.0 * (1 - x) + 0.0 * x
    else:
        Td = Td_init.copy()

    return Ts, Td


def spinup(Ts, Td, params, F_val=0.0, n_years=1000, case='both'):
    """Run to quasi-steady state at fixed F."""
    for n in range(n_years):
        Ts, Td = step_implicit(Ts, Td, params, F_val, case)
    return Ts, Td


def ramp(Ts, Td, params, F_start, F_end, n_years, case='both',
         save_every=10):
    """
    Ramp F linearly from F_start to F_end over n_years.
    """
    x = params['_x']
    Tf_o = params['Tf_o']
    Tf_a = params['Tf_a']

    F_arr = []
    Ts_pole_arr = []
    Td_pole_arr = []
    ice_o_arr = []
    ice_a_arr = []
    Ts_snaps = []
    Td_snaps = []

    for n in range(n_years):
        F_val = F_start + (F_end - F_start) * n / max(n_years - 1, 1)
        Ts, Td = step_implicit(Ts, Td, params, F_val, case)

        if n % save_every == 0:
            F_arr.append(F_val)
            Ts_pole_arr.append(Ts[-1])
            Td_pole_arr.append(Td[-1])

            # Ice edges
            ice_free_o = np.where(Ts > Tf_o)[0]
            ice_free_a = np.where(Ts > Tf_a)[0]
            if len(ice_free_o) > 0 and len(ice_free_o) < len(x):
                ice_o_arr.append(np.degrees(np.arcsin(x[ice_free_o[-1]])))
            else:
                ice_o_arr.append(90.0 if len(ice_free_o) == len(x) else 0.0)
            if len(ice_free_a) > 0 and len(ice_free_a) < len(x):
                ice_a_arr.append(np.degrees(np.arcsin(x[ice_free_a[-1]])))
            else:
                ice_a_arr.append(90.0 if len(ice_free_a) == len(x) else 0.0)

            Ts_snaps.append(Ts.copy())
            Td_snaps.append(Td.copy())

    return dict(
        F=np.array(F_arr),
        Ts_pole=np.array(Ts_pole_arr),
        Td_pole=np.array(Td_pole_arr),
        ice_edge_o=np.array(ice_o_arr),
        ice_edge_a=np.array(ice_a_arr),
        Ts_snapshots=Ts_snaps,
        Td_snapshots=Td_snaps,
    )


def ramp_up_down(params, F_min=0.0, F_max=10.0, n_spinup=1000,
                 n_ramp=15000, case='both', save_every=10):
    """
    Full ramp-up then ramp-down experiment.
    """
    p = params
    Ts, Td = initialize(p)

    # Spinup
    Ts, Td = spinup(Ts, Td, p, F_val=F_min, n_years=n_spinup, case=case)

    # Ramp up
    up = ramp(Ts, Td, p, F_min, F_max, n_ramp, case, save_every)
    Ts_end = up['Ts_snapshots'][-1]
    Td_end = up['Td_snapshots'][-1]

    # Spinup at F_max
    Ts_end, Td_end = spinup(Ts_end, Td_end, p, F_val=F_max,
                            n_years=n_spinup, case=case)

    # Ramp down
    down = ramp(Ts_end, Td_end, p, F_max, F_min, n_ramp, case, save_every)

    return up, down



def ramp_srm(Ts, Td, params, F_fixed, srm_start, srm_end, n_years,
             case='both', save_every=10):
    """Ramp SAI magnitude at fixed F."""
    x = params['_x']
    Tf_o = params['Tf_o']
    Tf_a = params['Tf_a']

    SRM_arr, Ts_pole_arr, Td_pole_arr = [], [], []
    ice_o_arr, ice_a_arr = [], []
    Ts_snaps, Td_snaps = [], []

    for n in range(n_years):
        srm = srm_start + (srm_end - srm_start) * n / max(n_years - 1, 1)
        params['sai_magnitude'] = srm
        Ts, Td = step_implicit(Ts, Td, params, F_fixed, case)

        if n % save_every == 0:
            SRM_arr.append(srm)
            Ts_pole_arr.append(Ts[-1])
            Td_pole_arr.append(Td[-1])

            ice_free_o = np.where(Ts > Tf_o)[0]
            ice_free_a = np.where(Ts > Tf_a)[0]
            if len(ice_free_o) > 0 and len(ice_free_o) < len(x):
                ice_o_arr.append(np.degrees(np.arcsin(x[ice_free_o[-1]])))
            else:
                ice_o_arr.append(90.0 if len(ice_free_o) == len(x) else 0.0)
            if len(ice_free_a) > 0 and len(ice_free_a) < len(x):
                ice_a_arr.append(np.degrees(np.arcsin(x[ice_free_a[-1]])))
            else:
                ice_a_arr.append(90.0 if len(ice_free_a) == len(x) else 0.0)

            Ts_snaps.append(Ts.copy())
            Td_snaps.append(Td.copy())

    return Ts, Td, dict(
        SRM=np.array(SRM_arr), Ts_pole=np.array(Ts_pole_arr),
        Td_pole=np.array(Td_pole_arr), ice_edge_o=np.array(ice_o_arr),
        ice_edge_a=np.array(ice_a_arr),
        Ts_snapshots=Ts_snaps, Td_snapshots=Td_snaps,
    )


def srm_up_down(params, F_fixed, srm_max=30.0, n_spinup=3000,
                n_ramp=15000, case='both', save_every=50):
    """Full SRM ramp-up then ramp-down at fixed F."""
    params['sai_magnitude'] = 0.0
    Ts, Td = initialize(params)

    Ts, Td = spinup(Ts, Td, params, F_val=F_fixed, n_years=n_spinup, case=case)

    Ts, Td, up = ramp_srm(Ts, Td, params, F_fixed, 0.0, srm_max, n_ramp,
                           case, save_every)

    params['sai_magnitude'] = srm_max
    Ts, Td = spinup(Ts, Td, params, F_val=F_fixed, n_years=n_spinup, case=case)

    _, _, down = ramp_srm(Ts, Td, params, F_fixed, srm_max, 0.0, n_ramp,
                          case, save_every)

    return up, down

    

# Diagnostics
def compute_vertical_heat_flux(Ts, Td, params, case='both'):
    _, k_vec, K_vec = compute_nonlinear_coeffs(Ts, params, case)
    Tf_o = params['Tf_o']
    T_SML = np.where(Ts > Tf_o, Ts, Tf_o)
    return k_vec * (Td - T_SML)


def compute_heat_transport(T, D, x, dx):
    N_x = len(T)
    x_half = np.zeros(N_x + 1)
    x_half[0] = 0.0
    x_half[-1] = 1.0
    x_half[1:-1] = 0.5 * (x[:-1] + x[1:])

    dTdx = np.zeros(N_x + 1)
    dTdx[1:-1] = (T[1:] - T[:-1]) / dx
    
    dTdx[0] = 0.0
    dTdx[-1] = 0.0

    HT = -D * (1.0 - x_half**2) * dTdx
    return 0.5 * (HT[:-1] + HT[1:])