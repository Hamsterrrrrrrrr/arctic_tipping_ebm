import numpy as np
import os
from numeric_solver_quasi_static import *

os.makedirs('results', exist_ok=True)

def make_params(regime, case):
    if regime == 'default':
        p = default_params()
    else:
        p = alt_params()
    p['N_x'] = 720
    if case == 'albedo_only':
        p['k_free'] = p['k_cov']
    return setup_params(p, dt=1.0)

cases = ['ocean_only', 'albedo_only', 'both']
regimes = ['default', 'alt']
F_max_map = {'default': 10.0, 'alt': 25.0}
F_snap = 5.0

for regime in regimes:
    for case in cases:
        p = make_params(regime, case)

        up, down = ramp_up_down(p, F_min=0.0, F_max=F_max_map[regime],
                                n_spinup=3000, n_ramp=15000,
                                case=case, save_every=10)

        # Save ramp up/down data 
        np.savez(f'results/ramp_{regime}_{case}.npz',
                 F_up=up['F'],
                 Ts_pole_up=up['Ts_pole'],
                 Td_pole_up=up['Td_pole'],
                 ice_edge_o_up=up['ice_edge_o'],
                 ice_edge_a_up=up['ice_edge_a'],
                 F_down=down['F'],
                 Ts_pole_down=down['Ts_pole'],
                 Td_pole_down=down['Td_pole'],
                 ice_edge_o_down=down['ice_edge_o'],
                 ice_edge_a_down=down['ice_edge_a'])

        # Save spatial snapshots at F_snap
        idx_up = np.argmin(np.abs(up['F'] - F_snap))
        idx_down = np.argmin(np.abs(down['F'] - F_snap))
        np.savez(f'results/snapshot_{regime}_{case}.npz',
                 x=p['_x'],
                 Ts_cold=up['Ts_snapshots'][idx_up],
                 Td_cold=up['Td_snapshots'][idx_up],
                 Ts_warm=down['Ts_snapshots'][idx_down],
                 Td_warm=down['Td_snapshots'][idx_down],
                 F_snap_up=up['F'][idx_up],
                 F_snap_down=down['F'][idx_down],
                 k_free=p['k_free'],
                 k_cov=p['k_cov'],
                 Tf_o=p['Tf_o'],
                 Tf_a=p['Tf_a'])

        print(f"  Snapshot at F={up['F'][idx_up]:.2f} (up), F={down['F'][idx_down]:.2f} (down)")

print("\n\nAll runs complete. Results saved to results/")