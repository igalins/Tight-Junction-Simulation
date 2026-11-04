"""Tests for ``flux_model='ghk'`` (option B2): GHK ion fluxes (``physics.ghk_flux``)
with compartment potentials chosen so that no compartment gains net charge
(``engine._charge_balanced_voltages``)."""
import dataclasses

import numpy as np
import pytest

from paracellular_transport.config import (
    PHYSICAL_CONSTANTS,
    TAL_STATE1,
    TAL_STATE2_AVG,
    TAL_STATE2_LADDER,
    TAL_STATE2_ORDER_10B_FIRST,
    TAL_STATE2_ORDER_1619_FIRST,
    TAL_STATE2_ORDER_ALTERNATING,
    TAL_STATE2_PARALLEL,
    TAL_STATE2_SEPARATE_JUNCTIONS,
    _tal_state2_strand_order,
    tal_state2_network,
)
from paracellular_transport.engine import (
    _junction_voltages,
    _prepare_network,
    _rates,
    build_scenario,
    permeability_mixing_curve,
    run_scenario,
    run_simulation,
    steady_state_for_scenario,
    with_simulation_time,
)
from paracellular_transport.physics import (
    calculate_flux,
    divalent_membrane_potential,
    ghk_flux,
    ghk_flux_derivative,
    goldmann_equation,
    nernst_equation,
)
from paracellular_transport.models import Compartment
from paracellular_transport.plotting import net_flow_into

R, F, T = PHYSICAL_CONSTANTS.R, PHYSICAL_CONSTANTS.F, 310
Z = np.array([1.0, -1.0, 2.0])  # Na, Cl, Mg


def ghk(scenario):
    return dataclasses.replace(scenario, flux_model='ghk')


def network_for(scenario, perturb=None):
    """Build ``scenario``, optionally scale its tj compartments' concentrations by
    random factors (seeded), and prepare its network."""
    compartments, pathway_junctions = build_scenario(scenario)
    if perturb is not None:
        rng = np.random.default_rng(perturb)
        for name, compartment in compartments.items():
            if name not in scenario.fixed_compartments:
                for ion in compartment.concentrations:
                    compartment.concentrations[ion] *= rng.uniform(0.6, 1.4)
    pathway_resistances = {p.name: p.resistance for p in scenario.pathways if p.resistance is not None}
    network = _prepare_network(pathway_junctions, pathway_resistances, scenario.fixed_compartments,
                               scenario.flux_model, scenario.ion_list)
    return compartments, pathway_junctions, network


def charge_fluxes(network, voltages):
    """Each junction's net charge flux at ``voltages``, from the GHK ion fluxes."""
    return np.array([
        sum(z * ghk_flux(j.permeabilities[ion], z, j.apical.concentrations[ion], j.basolateral.concentrations[ion], v, R, T, F)
            for ion, z in zip(('Na', 'Cl', 'Mg'), Z))
        for (_, j), v in zip(network['entries'], voltages)
    ])


def net_charges(concentrations):
    return concentrations['Na'] - concentrations['Cl'] + 2 * concentrations['Mg']


def at_steady_state(scenario):
    """A one-point ``SimulationResult`` recorded at ``scenario``'s steady state."""
    steady = steady_state_for_scenario(scenario)
    compartments, pathway_junctions = build_scenario(scenario)
    for name, compartment in compartments.items():
        compartment.concentrations.update(steady.concentrations[name])
    return run_simulation(
        compartments, pathway_junctions, with_simulation_time(scenario, t_end=0.0, n_output_points=1).settings,
        ion_list=scenario.ion_list, divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments, flux_model=scenario.flux_model,
    ), steady


def tep(result, scenario):
    return result.compartment_potential_history[scenario.fixed_compartments[-1]][-1]


class TestGhkFlux:
    @pytest.mark.parametrize("z, c_ap, c_bl", [(1, 50.0, 145.0), (-1, 45.0, 105.0), (2, 0.2, 0.5), (2, 3.0, 0.4)])
    def test_zero_at_the_ions_own_nernst_potential(self, z, c_ap, c_bl):
        e_nernst = nernst_equation(R, T, F, z, c_ap, c_bl, 'ion')
        assert ghk_flux(5.0, z, c_ap, c_bl, e_nernst, R, T, F) == pytest.approx(0.0, abs=1e-12 * 5.0 * c_bl)

    @pytest.mark.parametrize("z", [1, -1, 2])
    def test_reduces_to_the_linear_law_for_a_small_driving_force(self, z):
        c_ap, c_bl = 100.0, 100.5
        e_nernst = nernst_equation(R, T, F, z, c_ap, c_bl, 'ion')
        v = e_nernst + 1e-5
        linear = calculate_flux(e_nernst - v, 3.0, z,
                                Compartment('a', c_ap, c_ap, 1.0, c_ap), Compartment('b', c_bl, c_bl, 1.0, c_bl), 'Na')
        # The linear law uses the donor side, GHK in effect the mean: they differ by ~ the gradient.
        assert ghk_flux(3.0, z, c_ap, c_bl, v, R, T, F) == pytest.approx(linear, rel=1e-2)

    @pytest.mark.parametrize("v", [-0.04, -1e-3, -2e-5, 0.0, 3e-6, 0.02])
    def test_derivative_matches_finite_differences(self, v):
        args = (np.array([10.0, 1.0, 3.0]), Z, np.array([50.0, 45.0, 0.2]), np.array([145.0, 105.0, 0.5]))
        h = 1e-7
        numeric = (ghk_flux(*args, v + h, R, T, F) - ghk_flux(*args, v - h, R, T, F)) / (2 * h)
        assert ghk_flux_derivative(*args, v, R, T, F) == pytest.approx(numeric, rel=1e-6)

    def test_divalent_and_monovalent_goldman_potentials_carry_no_net_ghk_charge(self):
        """The model's potential equations are the zero-current potentials of the GHK flux."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            p = rng.uniform(0.5, 10, 3)
            c_ap, c_bl = rng.uniform(1, 250, 3), rng.uniform(1, 250, 3)
            c_ap[2], c_bl[2] = rng.uniform(0.05, 3, 2)
            v_div = divalent_membrane_potential(p[2], p[0], p[1], c_bl[2], c_ap[2], c_bl[0], c_ap[0], c_bl[1], c_ap[1], R, T, F)
            fluxes = ghk_flux(p, Z, c_ap, c_bl, v_div, R, T, F)
            assert Z @ fluxes == pytest.approx(0.0, abs=1e-10 * np.sum(np.abs(fluxes)))
            v_mono = goldmann_equation(R, T, F, p[0], p[1], c_ap[0], c_ap[1], c_bl[0], c_bl[1])
            fluxes = ghk_flux(p[:2], Z[:2], c_ap[:2], c_bl[:2], v_mono, R, T, F)
            assert Z[:2] @ fluxes == pytest.approx(0.0, abs=1e-10 * np.sum(np.abs(fluxes)))


class TestChargeBalancedPotentials:
    @pytest.mark.parametrize("scenario", [TAL_STATE2_LADDER, TAL_STATE2_PARALLEL, tal_state2_network(('10b', '16_19', '10b'), 4, 0.3)])
    def test_no_net_charge_flows_into_any_compartment_but_the_ground(self, scenario):
        _, _, network = network_for(ghk(scenario), perturb=1)
        voltages, _ = _junction_voltages(network, R, T, F, divalent=True)
        currents = charge_fluxes(network, voltages)
        inflow = network['incidence'].T @ currents
        free = [k for k, name in enumerate(network['nodes']) if name != network['ground']]
        assert np.max(np.abs(inflow[free])) < 1e-10 * np.max(np.abs(currents))

    def test_loop_free_chain_keeps_every_junction_at_its_own_goldman_potential(self):
        _, _, network = network_for(ghk(TAL_STATE2_ORDER_10B_FIRST), perturb=2)
        voltages, _ = _junction_voltages(network, R, T, F, divalent=True)
        own = [j.calculate_potentials(R, T, F, divalent=True) for _, j in network['entries']]
        assert voltages == pytest.approx(own, abs=1e-12)

    def test_parallel_pathways_act_like_one_junction_with_summed_permeabilities(self):
        """TAL_STATE2_AVG sums the two claudins' permeabilities, so under GHK it is
        the parallel scenario exactly, at any concentrations."""
        rates = []
        for scenario in (TAL_STATE2_PARALLEL, TAL_STATE2_AVG):
            compartments, pathway_junctions, network = network_for(ghk(scenario), perturb=3)
            r, _, _, compartment_potentials = _rates(compartments, pathway_junctions, network, R, T, F,
                                                     scenario.ion_list, True, PHYSICAL_CONSTANTS.Avogadro)
            rates.append(([r[n][ion] for n in ('B', 'C') for ion in ('Na', 'Cl', 'Mg')], compartment_potentials['D']))
        assert rates[0][0] == pytest.approx(rates[1][0], rel=1e-10)
        assert rates[0][1] == pytest.approx(rates[1][1], rel=1e-10)

    def test_loops_need_no_resistances(self):
        stripped = dataclasses.replace(TAL_STATE2_LADDER, pathways=tuple(
            dataclasses.replace(p, resistance=None, junctions=tuple(dataclasses.replace(j, resistance=None) for j in p.junctions))
            for p in TAL_STATE2_LADDER.pathways))
        with pytest.raises(ValueError, match="resistance"):
            run_scenario(with_simulation_time(stripped, 10.0, 2))
        assert run_scenario(with_simulation_time(ghk(stripped), 10.0, 2)).time_axis == [0.0, 10.0]


class TestGhkTimeCourseAndSteadyState:
    @pytest.mark.parametrize("scenario", [TAL_STATE2_AVG, TAL_STATE2_LADDER, TAL_STATE1])
    def test_every_tj_compartment_keeps_its_net_charge(self, scenario):
        result = run_scenario(with_simulation_time(ghk(scenario), 200.0, 21))
        for name, history in result.concentration_history.items():
            if name not in scenario.fixed_compartments:
                charge = net_charges({ion: np.array(values) for ion, values in history.items()})
                assert np.max(np.abs(charge - charge[0])) < 1e-6

    def test_steady_state_is_the_end_of_the_time_course(self):
        scenario = ghk(TAL_STATE2_ORDER_ALTERNATING)
        steady = steady_state_for_scenario(scenario)
        assert steady.success and steady.stable and steady.method == "root"
        result = run_scenario(with_simulation_time(scenario, 30 * steady.slowest_time_constant, 2))
        for name in ('B', 'C', 'D', 'E'):
            for ion in ('Na', 'Cl', 'Mg'):
                assert result.concentration_history[name][ion][-1] == pytest.approx(steady.concentrations[name][ion], rel=1e-6)

    def test_steady_state_keeps_the_initial_net_charges(self):
        scenario = ghk(TAL_STATE2_LADDER)
        steady = steady_state_for_scenario(scenario)
        initial = {c.name: net_charges({'Na': c.na_conc, 'Cl': c.cl_conc, 'Mg': c.mg_conc}) for c in scenario.compartments}
        for name in ('B1', 'B2', 'C1', 'C2'):
            assert net_charges(steady.concentrations[name]) == pytest.approx(initial[name], abs=1e-9)

    @pytest.mark.parametrize("scenario, expected", [
        # Cross-checked against an independent prototype (CHANGELOG 2026-11-03).
        (TAL_STATE1, 9.000),
        (TAL_STATE2_PARALLEL, 23.200),
        (TAL_STATE2_ORDER_10B_FIRST, 22.729),
        (TAL_STATE2_ORDER_ALTERNATING, 22.147),
        (TAL_STATE2_ORDER_1619_FIRST, 20.972),
    ])
    def test_steady_state_teps(self, scenario, expected):
        result, steady = at_steady_state(ghk(scenario))
        assert steady.success and steady.stable
        assert tep(result, scenario) == pytest.approx(expected, abs=1e-3)

    def test_lateral_arrangement_does_not_matter_in_an_aligned_grid(self):
        """Parallel, averaged, separate junctions and the ladder share one steady
        state: the averaged chain's profile in both columns solves the two-column
        system, and vertical strands between identical compartments carry nothing."""
        reference, _ = at_steady_state(ghk(TAL_STATE2_AVG))
        for scenario in (TAL_STATE2_PARALLEL, TAL_STATE2_SEPARATE_JUNCTIONS, TAL_STATE2_LADDER,
                         tal_state2_network(('10b', '16_19'), lateral_coupling=100.0)):
            result, _ = at_steady_state(ghk(scenario))
            assert tep(result, scenario) == pytest.approx(tep(reference, TAL_STATE2_AVG), abs=1e-6)
            assert net_flow_into(result, 'D', 'Mg')[-1] == pytest.approx(net_flow_into(reference, 'D', 'Mg')[-1], rel=1e-6)
            for flows in result.flow_history.get('lateral', {}).values():
                assert max(abs(flows[ion][-1]) for ion in flows) < 1e-6 * abs(net_flow_into(result, 'D', 'Na')[-1])

    def test_the_claudin_still_matters(self):
        teps = [tep(at_steady_state(ghk(_tal_state2_strand_order((claudin,) * 3)))[0], TAL_STATE2_AVG) for claudin in ('10b', '16_19')]
        assert teps[0] == pytest.approx(25.071, abs=1e-3)
        assert teps[1] == pytest.approx(17.185, abs=1e-3)

    def test_state1_clamp_acts_transepithelially(self):
        """The clamp fixes lumen to blood; the tj compartments' potentials are free."""
        result, _ = at_steady_state(ghk(TAL_STATE1))
        strands = [values[-1] for values in result.potential_history['10b'].values()]
        assert sum(strands) == pytest.approx(9.0, abs=1e-9)
        assert max(strands) - min(strands) > 0.1


class TestGhkValidation:
    def test_default_flux_model_is_linear(self):
        assert TAL_STATE2_PARALLEL.flux_model == 'linear'

    def test_raises_for_an_unknown_flux_model(self):
        with pytest.raises(ValueError, match="flux_model"):
            run_scenario(dataclasses.replace(TAL_STATE2_AVG, flux_model='nonlinear'))

    def test_raises_when_only_some_junctions_are_clamped(self):
        pathway = TAL_STATE1.pathways[0]
        junctions = (dataclasses.replace(pathway.junctions[0], voltage_clamp=None),) + pathway.junctions[1:]
        scenario = ghk(dataclasses.replace(TAL_STATE1, pathways=(dataclasses.replace(pathway, junctions=junctions),)))
        with pytest.raises(ValueError, match="every junction or none"):
            run_scenario(with_simulation_time(scenario, 1.0, 2))

    def test_permeability_mixing_curve_is_linear_only(self):
        with pytest.raises(ValueError, match="flux_model"):
            permeability_mixing_curve(ghk(TAL_STATE2_PARALLEL))
