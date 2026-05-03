import numpy as np
import os
from numeric_solver_quasi_static import *

os.makedirs('results', exist_ok=True)

patterns = ['polar','midlat']
F_values = [9.0, 10.0]
srm_max = 30.0

for F_fixed in F_values:
    for pattern in patterns:
        
        p = default_params()
        p['N_x'] = 720
        p['sai_pattern'] = pattern
        p = setup_params(p, dt=1.0)

        up, down = srm_up_down(p, F_fixed=F_fixed, srm_max=srm_max,
                               n_spinup=3000, n_ramp=15000,
                               case='both', save_every=10)

        np.savez(f'results/srm_F{F_fixed:.0f}_{pattern}.npz',
                 SRM_up=up['SRM'],
                 Ts_pole_up=up['Ts_pole'],
                 Td_pole_up=up['Td_pole'],
                 ice_edge_o_up=up['ice_edge_o'],
                 ice_edge_a_up=up['ice_edge_a'],
                 SRM_down=down['SRM'],
                 Ts_pole_down=down['Ts_pole'],
                 Td_pole_down=down['Td_pole'],
                 ice_edge_o_down=down['ice_edge_o'],
                 ice_edge_a_down=down['ice_edge_a'],
                 F_fixed=F_fixed,
                 pattern=pattern)
