import contextlib
import io
import unittest

import numpy as np
import xarray as xr

from core_fct.cls_main import Model
from oscar_wrapper_reference import OSCARWrapperMultigas


def make_model():
    model = Model('Checkpoint test')
    model.process('D_Tg', ('D_Tg', 'Eff', 'lag'),
                  None, lambda var, par: var.Eff - var.lag,
                  lambda par: xr.DataArray(np.float64(0.123456789)), units='K')
    model.process('lag', ('lag', 'D_Tg'),
                  lambda var, par: 0.25 * var.lag + 0.1 * var.D_Tg)
    model.process('diagnostic', ('D_Tg',), lambda var, par: 2 * var.D_Tg)
    return model


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.model = make_model()
        self.params = xr.Dataset()
        self.forcing = xr.Dataset(
            {'Eff': ('year', [8., 9., 11., 15.])}, coords={'year': [2015, 2016, 2017, 2018]}
        )
        self.options = dict(dtype=float, nt=3, adapt_nt=False, var_keep=['diagnostic'])

    def test_resume_uses_end_of_year_state(self):
        out, final, states = self.model(
            None, self.params, self.forcing, get_final=True,
            save_states_at=[2015, 2016, 2018], **self.options,
        )
        self.assertEqual(set(states), {2015, 2016, 2018})
        self.assertEqual(set(states[2016].data_vars), {'D_Tg', 'lag'})
        self.assertNotEqual(float(states[2016].D_Tg), float(out.D_Tg.sel(year=2016)))
        for year in (2015, 2016):
            resumed, resumed_final = self.model(
                states[year], self.params, self.forcing.sel(year=slice(year, None)),
                get_final=True, **self.options,
            )
            xr.testing.assert_identical(resumed_final, final)
            xr.testing.assert_identical(resumed.isel(year=slice(1, None)), out.sel(year=slice(year + 1, None)))

    def test_single_date_returns_initial_and_final_state(self):
        forcing = self.forcing.isel(year=slice(0, 1))
        ini = xr.Dataset({'D_Tg': 3., 'lag': 1.})
        out, final, states = self.model(
            ini, self.params, forcing, get_final=True, save_states_at=[2015], **self.options,
        )
        xr.testing.assert_identical(states[2015], ini)
        xr.testing.assert_equal(final.drop_vars('year'), ini)
        self.assertEqual(float(out.D_Tg.isel(year=0)), 3.)

        plain = self.model(ini, self.params, forcing, **self.options)
        with_states, empty = self.model(ini, self.params, forcing, save_states_at=[], **self.options)
        self.assertEqual(empty, {})
        xr.testing.assert_identical(plain, with_states)

    def test_checkpointed_jacobian_matches_full_runs(self):
        wrapper = OSCARWrapperMultigas.__new__(OSCARWrapperMultigas)
        wrapper.GASES = ['CO2']
        wrapper.GAS_TO_OSCAR = {'CO2': 'Eff'}
        wrapper.years = np.array([2015, 2016, 2020, 2023])
        wrapper.T = len(wrapper.years)
        wrapper._oscar_years = np.arange(2015, 2024)
        wrapper._For_template = xr.Dataset(
            {'Eff': ('year', np.zeros(len(wrapper._oscar_years)))},
            coords={'year': wrapper._oscar_years},
        )
        wrapper.Par = self.params
        wrapper.Ini = xr.Dataset({'D_Tg': ('config', [1.]), 'lag': ('config', [0.])})
        wrapper._OSCAR = self.model
        emissions = {'CO2': np.array([2.1, 3.2, 4.3, 2.4])}
        eps = 0.05
        for interp in ('step', 'linear'):
            with self.subTest(interp=interp):
                wrapper.interp = interp
                base, jac = wrapper.jacobian_fast(emissions, eps=eps)
                full_base = wrapper.forward(emissions, nt=2, adapt_nt=False)
                np.testing.assert_array_equal(base, full_base)
                for j in range(wrapper.T):
                    perturbed = {'CO2': emissions['CO2'].copy()}
                    perturbed['CO2'][j] += eps
                    full = wrapper.forward(perturbed, nt=2, adapt_nt=False)
                    np.testing.assert_array_equal(jac['CO2'][:, j], (full - full_base) / eps)
