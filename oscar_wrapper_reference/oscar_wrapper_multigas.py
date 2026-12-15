"""
oscar_wrapper_multigas.py
-------------------------
Multi-gas interface between DICE and OSCAR v3.3.

Usage
-----
    import numpy as np
    from oscar_wrapper_reference import OSCARWrapperMultigas

    wrapper = OSCARWrapperMultigas(years=np.arange(2015, 2101, 5))
    T = wrapper.T

    E = {
        'CO2': np.full(T, 10.0),   # PgC/yr  — fossil CO2
        'CH4': np.full(T, 350.0),  # TgC/yr  — methane
        'N2O': np.full(T, 7.0),    # TgN/yr  — nitrous oxide
        'CO':  np.full(T, 600.0),  # TgC/yr  — carbon monoxide
        'NOX': np.full(T, 50.0),   # TgN/yr  — nitrogen oxides
        'SO2': np.full(T, 60.0),   # TgS/yr  — sulfur dioxide
        'NH3': np.full(T, 40.0),   # TgN/yr  — ammonia
        'VOC': np.full(T, 150.0),  # Tg/yr   — volatile organic compounds
    }

    D_Tg       = wrapper.forward(E)
    D_Tg, J    = wrapper.jacobian_fast(E, n_jobs=-1)
    # J['CO2'].shape == J['CH4'].shape == ... == (T, T)
    # J[gas][i,j] = dD_Tg[i] / dE_gas[j]

Units
-----
    CO2 : PgC yr-1    (OSCAR variable Eff)
    CH4 : TgC yr-1    (OSCAR variable E_CH4)
    N2O : TgN yr-1    (OSCAR variable E_N2O)
    CO  : TgC yr-1    (OSCAR variable E_CO)
    NOX : TgN yr-1    (OSCAR variable E_NOX)
    SO2 : TgS yr-1    (OSCAR variable E_SO2)
    NH3 : TgN yr-1    (OSCAR variable E_NH3)
    VOC : Tg yr-1     (OSCAR variable E_VOC)

Notes
-----
- CO2, CH4, N2O are emission-driven (prescribed D_CO2, D_CH4, D_N2O are dropped).
- CO, NOX, SO2, NH3, VOC are always emission-driven in OSCAR (no concentration
  prescription exists for these gases).
- BC, OC, halocarbons (E_Xhalo), land-use (Eluc, d_Acover, …) and RF drivers
  (solar, volcanic) follow the reference SSP scenario.
- Each finite-difference run restarts from the last baseline state before
  the perturbed emissions take effect.
"""

import os
import sys
import numpy as np
import xarray as xr
from joblib import Parallel, delayed

_OSCAR_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
)

# Full ordered list of supported gases
ALL_GASES = ['CO2', 'CH4', 'N2O', 'CO', 'NOX', 'SO2', 'NH3', 'VOC']

# For backwards compatibility
GASES = ALL_GASES

# Mapping from user gas name to OSCAR For variable name
_FULL_GAS_TO_OSCAR = {
    'CO2': 'Eff',
    'CH4': 'E_CH4',
    'N2O': 'E_N2O',
    'CO':  'E_CO',
    'NOX': 'E_NOX',
    'SO2': 'E_SO2',
    'NH3': 'E_NH3',
    'VOC': 'E_VOC',
}

# For backwards compatibility
GAS_TO_OSCAR = _FULL_GAS_TO_OSCAR

# Concentration variables that must be dropped to make a gas emission-driven
_CONC_DROP = {'CO2': 'D_CO2', 'CH4': 'D_CH4', 'N2O': 'D_N2O'}

# Default finite-difference steps in the emission units listed above
DEFAULT_EPS = {
    'CO2': 1e-2,   # PgC/yr
    'CH4': 1e-1,   # TgC/yr
    'N2O': 1e-3,   # TgN/yr
    'CO':  1e-1,   # TgC/yr
    'NOX': 1e-2,   # TgN/yr
    'SO2': 1e-1,   # TgS/yr
    'NH3': 1e-2,   # TgN/yr
    'VOC': 1e-1,   # Tg/yr
}


class OSCARWrapperMultigas:
    """
    Multi-gas wrapper around OSCAR v3.3 for DICE optimisation.

    Parameters
    ----------
    years : array-like of int
        DICE time axis, e.g. np.arange(2015, 2101, 5).
    gases : list of str or None
        Subset of gases to control.  ``None`` (default) means all 8 gases.
        Non-controlled gases keep their reference SSP scenario values.
    scen_ref : str
        Reference SSP for non-controlled forcings.  Default: 'SSP2-4.5'.
    mod_region : str
        OSCAR region configuration.  Default: 'RCP_5reg'.
    interp : str
        'step' or 'linear'.  Default: 'step'.
    """

    def __init__(self, years, gases=None, scen_ref='SSP2-4.5',
                 mod_region='RCP_5reg', interp='step'):
        if interp not in ('step', 'linear'):
            raise ValueError(f"interp must be 'step' or 'linear', got {interp!r}")
        if gases is None:
            gases = list(ALL_GASES)
        unknown = [g for g in gases if g not in _FULL_GAS_TO_OSCAR]
        if unknown:
            raise ValueError(
                f'Unknown gases: {unknown}. '
                f'Supported: {list(_FULL_GAS_TO_OSCAR)}'
            )
        self.GASES        = list(gases)
        self.GAS_TO_OSCAR = {g: _FULL_GAS_TO_OSCAR[g] for g in self.GASES}

        self.years      = np.array(years, dtype=int)
        self.T          = len(self.years)
        self.scen_ref   = scen_ref
        self.mod_region = mod_region
        self.interp     = interp

        self._add_oscar_to_path()
        self._load_params()
        self._run_historical()
        self._build_for_template()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _add_oscar_to_path(self):
        for p in [_OSCAR_DIR, os.path.join(_OSCAR_DIR, 'run_scripts')]:
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(_OSCAR_DIR)

    def _load_params(self):
        from core_fct.mod_process import OSCAR
        from core_fct.fct_loadP import load_all_param
        from core_fct.fct_genMC import generate_config

        self._OSCAR = OSCAR
        Par0 = load_all_param(self.mod_region)
        self.Par = generate_config(Par0, nMC=1)

    def _run_historical(self):
        """Run 1750-2014 (concentration-driven) to get initial conditions."""
        from run_scripts.get_SSP_drivers import For_hist

        Par_extra = For_hist.drop(
            [v for v in For_hist if 'year' in For_hist[v].dims]
        )
        For_hist_t = For_hist.drop(
            [v for v in For_hist if 'year' not in For_hist[v].dims]
        )
        self.Par = xr.merge([self.Par, Par_extra])

        print('OSCARWrapperMultigas — running historical period (1750-2014)...')
        _, self.Ini = self._OSCAR(
            Ini=None, Par=self.Par, For=For_hist_t,
            get_final=True, keep_prog=False, var_keep=[],
            no_warnings=True,
        )
        print('OSCARWrapperMultigas — historical run complete.')

    def _build_for_template(self):
        """
        Build the scenario For template from the reference SSP.

        - Concentration variables (D_CO2, D_CH4, D_N2O) are dropped only for
          gases in self.GASES, making them emission-driven.
        - Emission variables for controlled gases are zeroed → filled by _make_for().
        - Non-controlled gases keep their SSP scenario values.
        """
        from run_scripts.get_SSP_drivers import For_scen

        yr0, yr1 = int(self.years[0]), int(self.years[-1])
        For_ref = (
            For_scen
            .sel(scen=self.scen_ref, drop=True)
            .sel(year=slice(yr0, yr1))
        )

        conc_to_drop = [_CONC_DROP[g] for g in self.GASES if g in _CONC_DROP]
        For_ref = For_ref.drop_vars(conc_to_drop, errors='ignore')

        for oscar_var in self.GAS_TO_OSCAR.values():
            if oscar_var in For_ref:
                For_ref[oscar_var] = xr.zeros_like(For_ref[oscar_var])

        self._For_template  = For_ref
        self._oscar_years   = For_ref.year.values

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assign_gas(self, For, oscar_var, E_annual):
        """
        Fill `oscar_var` in For from a global annual 1-D array.
        Distributes uniformly across the reg_land dimension when present.
        """
        da = For[oscar_var]
        if 'reg_land' in da.dims:
            n_reg = da.sizes['reg_land']
            # xarray dimension order varies — use positional axes carefully
            year_axis = list(da.dims).index('year')
            if year_axis == 0:
                da.values[:] = E_annual[:, np.newaxis] / n_reg
            else:
                da.values[:] = E_annual[np.newaxis, :] / n_reg
        else:
            da.values[:] = E_annual

    def _interpolate_gas(self, E_global_g, dice_yrs, oscar_yrs):
        """
        Convert a DICE-step emission array to an annual array over oscar_yrs.
        E_global_g : 1-D array aligned with dice_yrs.
        """
        E_g = np.asarray(E_global_g, dtype=np.float32)
        if self.interp == 'step':
            idx = np.searchsorted(dice_yrs, oscar_yrs, side='right') - 1
            return E_g[np.clip(idx, 0, len(E_g) - 1)]
        else:
            return np.interp(oscar_yrs, dice_yrs, E_g).astype(np.float32)

    def _make_for(self, E_dict, start_year=None):
        """Interpolate the full emissions path onto the requested annual slice."""
        For = self._For_template.sel(year=slice(start_year, None)).copy(deep=True)
        for gas, oscar_var in self.GAS_TO_OSCAR.items():
            E_annual = self._interpolate_gas(E_dict[gas], self.years, For.year.values)
            self._assign_gas(For, oscar_var, E_annual)
        return For

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(self, E_dict, nt=8, adapt_nt=True):
        """
        Run OSCAR for multi-gas emission trajectories.

        Parameters
        ----------
        E_dict : dict {gas: array_T}
            Keys must include all 8 gases in GASES.
        nt : int   — sub-steps per year. Default: 2.
        adapt_nt : bool — dynamic nt. Default: False.

        Returns
        -------
        D_Tg : np.ndarray (T,)
        """
        self._check_E_dict(E_dict)
        For = self._make_for(E_dict)
        Out = self._OSCAR(
            Ini=self.Ini, Par=self.Par, For=For,
            keep_prog=False, var_keep=['D_Tg'],
            nt=nt, adapt_nt=adapt_nt, no_warnings=True,
        )
        D_Tg_annual = Out.D_Tg.mean('config').values
        idx = np.searchsorted(self._oscar_years, self.years)
        return D_Tg_annual[idx]

    def jacobian_fast(self, E_dict, eps=None, nt=2, adapt_nt=False, n_jobs=1):
        """
        Estimate the Jacobian with one baseline run and checkpointed perturbations.

        Column j uses the last baseline state before a change to E_g[j] affects
        the annual drivers. The restart year supplies initial conditions, so
        the first integrated year is the following one.

        Parameters
        ----------
        E_dict   : dict {gas: array_T}
        eps      : None | float | dict {gas: float}
            Finite-difference step. None → DEFAULT_EPS per gas.
        nt       : int   — sub-steps per year.
        adapt_nt : bool  — dynamic nt adaptation.
        n_jobs   : int   — parallel workers (-1 = all cores).

        Returns
        -------
        D_Tg   : np.ndarray (T,)
        J_dict : dict {gas: np.ndarray (T, T)}
            J_dict[gas][i, j] = dD_Tg[i] / dE_gas[j]
        """
        self._check_E_dict(E_dict)
        E_dict = {g: np.asarray(E_dict[g], dtype=np.float64) for g in self.GASES}
        T = self.T

        eps_dict = self._resolve_eps(eps)

        restart_years = self.years.copy()
        # Linear interpolation can change emissions between the previous knot
        # and the perturbed knot. A step changes emissions at the perturbed year.
        restart_years[1:] = self.years[:-1] if self.interp == 'linear' else self.years[1:] - 1
        dtype = np.float32
        baseline, states = self._OSCAR(
            Ini=self.Ini, Par=self.Par, For=self._make_for(E_dict), dtype=dtype,
            save_states_at=restart_years, keep_prog=False, var_keep=['D_Tg'],
            nt=nt, adapt_nt=adapt_nt, no_warnings=True,
        )
        D_Tg_base = baseline.D_Tg.mean('config').sel(year=self.years).values

        # Keep the checkpoint dtypes. Some equations promote intermediates
        # even when the original inputs were cast to float32.
        Par = self.Par.astype(dtype)

        def _perturb_from(gas, j):
            E_pert = {g: arr.copy() for g, arr in E_dict.items()}
            E_pert[gas][j] += eps_dict[gas]
            year = restart_years[j]
            For = self._make_for(E_pert, year).astype(dtype)
            Out = self._OSCAR(
                Ini=states[year], Par=Par, For=For, dtype=None,
                keep_prog=False, var_keep=['D_Tg'],
                nt=nt, adapt_nt=adapt_nt, no_warnings=True,
            )
            return Out.D_Tg.mean('config').sel(year=self.years[j:]).values

        pairs = [(gas, j) for gas in self.GASES for j in range(T)]
        results = Parallel(n_jobs=n_jobs, backend='loky')(
            delayed(_perturb_from)(gas, j) for gas, j in pairs
        )

        J_dict = {gas: np.zeros((T, T)) for gas in self.GASES}
        for (gas, j), D_Tg_pert in zip(pairs, results):
            J_dict[gas][j:, j] = (D_Tg_pert - D_Tg_base[j:]) / eps_dict[gas]

        return D_Tg_base, J_dict

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_E_dict(self, E_dict):
        missing = [g for g in self.GASES if g not in E_dict]
        if missing:
            raise ValueError(f'Missing gases in E_dict: {missing}')
        wrong_len = [
            g for g in self.GASES
            if len(E_dict[g]) != self.T
        ]
        if wrong_len:
            raise ValueError(
                f'Wrong length for gases {wrong_len}: expected {self.T}, '
                f'got {[len(E_dict[g]) for g in wrong_len]}'
            )

    def _resolve_eps(self, eps):
        if eps is None:
            return {g: DEFAULT_EPS[g] for g in self.GASES}
        if isinstance(eps, dict):
            return {g: eps.get(g, DEFAULT_EPS[g]) for g in self.GASES}
        return {g: float(eps) for g in self.GASES}
