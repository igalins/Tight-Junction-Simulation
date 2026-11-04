"""Tests for the nodal analysis that gives every compartment one potential
(``engine._prepare_network``/``_junction_voltages``) and the strand-network
scenarios built on it (``config.tal_state2_network``)."""
import numpy as np
import pytest

from paracellular_transport.config import (
    PHYSICAL_CONSTANTS,
    TAL_STATE1,
    TAL_STATE2_AVG,
    TAL_STATE2_LADDER,
    TAL_STATE2_ORDER_10B_FIRST,
    TAL_STATE2_PARALLEL,
    TAL_STATE2_SEPARATE_JUNCTIONS,
    _tal_state2_strand_order,
    tal_state2_network,
)
from paracellular_transport.engine import (
    _junction_voltages,
    _prepare_network,
    build_scenario,
    run_scenario,
    run_simulation,
    steady_state_for_scenario,
    transepithelial_potential,
    with_simulation_time,
)
from paracellular_transport.models import Compartment, Junctions
from paracellular_transport.physics import shared_voltage
from paracellular_transport.plotting import net_flow_into

R, F, T = PHYSICAL_CONSTANTS.R, PHYSICAL_CONSTANTS.F, 310


def pathway_resistances(scenario):
    return {p.name: p.resistance for p in scenario.pathways if p.resistance is not None}


def solved_network(scenario):
    """Build ``scenario`` and solve its network once, at the initial concentrations.

    Returns ``(network, voltages, phi, emfs)``; ``emfs`` are the junctions' own
    Goldman-family potentials, i.e. what each junction would have on its own."""
    _, pathway_junctions = build_scenario(scenario)
    network = _prepare_network(pathway_junctions, pathway_resistances(scenario), scenario.fixed_compartments)
    voltages, phi = _junction_voltages(network, R, T, F, divalent=scenario.divalent)
    emfs = np.array([j.calculate_potentials(R, T, F, divalent=scenario.divalent) for _, j in network['entries']])
    return network, voltages, phi, emfs


def by_key(network, values):
    return {f"{j.apical.name}->{j.basolateral.name}": v for (_, j), v in zip(network['entries'], values)}


def at_steady_state(scenario):
    """A one-point ``SimulationResult`` recorded at ``scenario``'s steady state."""
    steady = steady_state_for_scenario(scenario)
    compartments, pathway_junctions = build_scenario(scenario)
    for name, compartment in compartments.items():
        compartment.concentrations.update(steady.concentrations[name])
    return run_simulation(
        compartments, pathway_junctions, with_simulation_time(scenario, t_end=0.0, n_output_points=1).settings,
        ion_list=scenario.ion_list, divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments, pathway_resistances=pathway_resistances(scenario),
    )


def ladder_loops(v):
    """Sum of junction voltages around each of the 3 independent loops of the
    3-strand, 2-column ladder (lumen A, rows B and C, blood D)."""
    return [
        v['A->B1'] + v['B1->B2'] - v['A->B2'],
        v['B1->C1'] + v['C1->C2'] - v['B2->C2'] - v['B1->B2'],
        v['C1->D'] - v['C2->D'] - v['C1->C2'],
    ]


class TestKirchhoffLaws:
    def test_voltages_sum_to_zero_around_every_loop(self):
        network, voltages, _, _ = solved_network(TAL_STATE2_LADDER)
        assert ladder_loops(by_key(network, voltages)) == pytest.approx([0.0] * 3, abs=1e-15)

    def test_per_junction_potentials_alone_would_violate_the_loop_law(self):
        """Why the network solve is needed at all: each junction's own Goldman-family
        potential, computed one junction at a time, does not sum to zero around a loop."""
        network, _, _, emfs = solved_network(TAL_STATE2_LADDER)
        assert max(abs(s) for s in ladder_loops(by_key(network, emfs))) > 1e-3  # volts

    def test_no_net_current_into_any_compartment_but_the_ground(self):
        network, voltages, _, emfs = solved_network(TAL_STATE2_LADDER)
        currents = network['conductances'] * (emfs - voltages)
        net_outflow = network['incidence'].T @ currents
        assert np.max(np.abs(currents)) > 0  # a current does circulate through the loops ...
        assert net_outflow[network['free']] == pytest.approx(0.0, abs=1e-12 * np.max(np.abs(currents)))  # ... but none piles up


class TestReducesToTheEarlierPerJunctionPhysics:
    @pytest.mark.parametrize("resistances", [None, (1.0, 1e3, 1e-3, 7.0, 0.5)])
    def test_chain_keeps_every_junction_at_its_own_potential_whatever_the_resistances(self, resistances):
        _, pathway_junctions = build_scenario(TAL_STATE2_ORDER_10B_FIRST)
        if resistances is not None:
            for j, r in zip(pathway_junctions['chain'], resistances):
                j.resistance = r
        network = _prepare_network(pathway_junctions, None, TAL_STATE2_ORDER_10B_FIRST.fixed_compartments)
        voltages, _ = _junction_voltages(network, R, T, F, divalent=True)
        own = [j.calculate_potentials(R, T, F, divalent=True) for j in pathway_junctions['chain']]
        # abs: one junction's own potential is exactly 0 (equal concentrations on both
        # sides), where resistances spanning 1e6 leave ~1e-12 V of roundoff.
        assert voltages == pytest.approx(own, rel=1e-12, abs=1e-10)

    def test_two_parallel_branches_share_the_shared_voltage(self):
        a = Compartment('A', na_conc=150.0, cl_conc=120.0, volume=8e-20, mg_conc=1.0)
        b = Compartment('B', na_conc=60.0, cl_conc=50.0, volume=8e-20, mg_conc=0.3)
        j1 = Junctions(a, b, 10.0, 1.0, 3.0, resistance=14.0)
        j2 = Junctions(a, b, 2.5, 1.0, 8.5, resistance=19.0)
        network = _prepare_network({'10b': [j1], '16_19': [j2]}, None, ('A', 'B'))
        voltages, _ = _junction_voltages(network, R, T, F, divalent=True)
        expected = shared_voltage(j1.calculate_potentials(R, T, F, True), j2.calculate_potentials(R, T, F, True), 14.0, 19.0)
        assert voltages == pytest.approx([expected, expected], rel=1e-12)

    def test_three_parallel_branches_share_the_millman_voltage(self):
        """More than 2 parallel pathways are now possible; shared_voltage only covered 2."""
        a = Compartment('A', na_conc=150.0, cl_conc=120.0, volume=8e-20, mg_conc=1.0)
        b = Compartment('B', na_conc=60.0, cl_conc=50.0, volume=8e-20, mg_conc=0.3)
        branches = [Junctions(a, b, 10.0, 1.0, 3.0, resistance=14.0), Junctions(a, b, 2.5, 1.0, 8.5, resistance=19.0), Junctions(a, b, 1.0, 4.0, 1.0, resistance=7.0)]
        network = _prepare_network({f"p{i}": [j] for i, j in enumerate(branches)}, None, ('A', 'B'))
        voltages, _ = _junction_voltages(network, R, T, F, divalent=True)
        u = np.array([j.calculate_potentials(R, T, F, True) for j in branches])
        g = 1 / np.array([j.resistance for j in branches])
        assert voltages == pytest.approx([np.sum(g * u) / np.sum(g)] * 3, rel=1e-12)

    @pytest.mark.parametrize("scenario", [TAL_STATE1, TAL_STATE2_AVG, TAL_STATE2_PARALLEL])
    def test_blood_potential_is_the_transepithelial_potential_of_a_chain(self, scenario):
        result = run_scenario(with_simulation_time(scenario, t_end=10.0, n_output_points=5))
        lumen, blood = scenario.fixed_compartments
        assert result.compartment_potential_history[lumen] == pytest.approx([0.0] * 5, abs=1e-12)
        for pathway_history in result.potential_history.values():
            assert result.compartment_potential_history[blood] == pytest.approx(transepithelial_potential(pathway_history), rel=1e-12)


class TestStrandNetworkScenarios:
    def test_separate_junctions_combine_like_two_thevenin_sources(self):
        """kappa = 0: two chains sharing only lumen and blood. Each chain is one
        Thevenin source (its summed potentials behind its summed resistance), and
        the transepithelial potential is Millman's combination of the two."""
        network, voltages, phi, emfs = solved_network(TAL_STATE2_SEPARATE_JUNCTIONS)
        chain_emf, chain_resistance = {}, {}
        for (name, _), u in zip(network['entries'], emfs):
            chain_emf[name] = chain_emf.get(name, 0.0) + u
        for pathway in TAL_STATE2_SEPARATE_JUNCTIONS.pathways:
            chain_resistance[pathway.name] = pathway.resistance * len(pathway.junctions)
        expected = sum(chain_emf[n] / chain_resistance[n] for n in chain_emf) / sum(1 / chain_resistance[n] for n in chain_emf)
        assert phi[network['nodes'].index('D')] == pytest.approx(expected, rel=1e-12)

        result = run_scenario(with_simulation_time(TAL_STATE2_SEPARATE_JUNCTIONS, t_end=0.0, n_output_points=1))
        assert result.compartment_potential_history['D'][0] == pytest.approx(-expected * 1000, rel=1e-12)

    def test_laterally_uniform_grid_equals_the_chain(self):
        """By symmetry every compartment of a row is identical, so vertical strands carry nothing."""
        chain = steady_state_for_scenario(_tal_state2_strand_order(('10b',) * 3))
        grid_scenario = tal_state2_network(('10b',) * 3, lateral_coupling=1.0)
        grid = steady_state_for_scenario(grid_scenario)
        for row in 'BC':
            for col in (1, 2, 3):
                for ion in ('Na', 'Cl', 'Mg'):
                    assert grid.concentrations[f"{row}{col}"][ion] == pytest.approx(chain.concentrations[row][ion], rel=1e-8)

        result = at_steady_state(grid_scenario)
        through_columns = abs(net_flow_into(result, 'D', 'Na')[0])
        for ions in result.flow_history['lateral'].values():
            for ion in ('Na', 'Cl', 'Mg'):
                assert abs(ions[ion][0]) < 1e-9 * through_columns

    def test_vertical_strands_change_the_result_of_a_mixed_network(self):
        separate = at_steady_state(TAL_STATE2_SEPARATE_JUNCTIONS).compartment_potential_history['D'][0]
        ladder = at_steady_state(TAL_STATE2_LADDER).compartment_potential_history['D'][0]
        assert abs(ladder - separate) > 0.1  # mV

    def test_ladder_steady_state_is_stable_and_reached_by_run_simulation(self):
        steady = steady_state_for_scenario(TAL_STATE2_LADDER)
        assert steady.success and steady.stable
        result = run_scenario(with_simulation_time(TAL_STATE2_LADDER, t_end=15 * steady.slowest_time_constant, n_output_points=2))
        for name in ('B1', 'B2', 'C1', 'C2'):
            for ion in ('Na', 'Cl', 'Mg'):
                assert result.concentration_history[name][ion][-1] == pytest.approx(steady.concentrations[name][ion], rel=1e-5)

    def test_every_ion_is_conserved_through_the_network_at_steady_state(self):
        result = at_steady_state(TAL_STATE2_LADDER)
        for ion in ('Na', 'Cl', 'Mg'):
            into_blood = net_flow_into(result, 'D', ion)[0]
            assert -net_flow_into(result, 'A', ion)[0] == pytest.approx(into_blood, rel=1e-8)
            for name in ('B1', 'B2', 'C1', 'C2'):
                assert abs(net_flow_into(result, name, ion)[0]) < 1e-8 * abs(into_blood)


class TestNetworkValidation:
    def _compartments(self, *names):
        return {name: Compartment(name, na_conc=100.0, cl_conc=100.0, volume=8e-20, mg_conc=0.5) for name in names}

    def test_raises_for_a_disconnected_network(self):
        c = self._compartments('A', 'B', 'C', 'D')
        pathway_junctions = {'p': [Junctions(c['A'], c['B'], 1.0, 1.0, 1.0), Junctions(c['C'], c['D'], 1.0, 1.0, 1.0)]}
        with pytest.raises(ValueError, match="connected"):
            _prepare_network(pathway_junctions, None, ('A', 'D'))

    def test_raises_for_a_voltage_clamp_inside_a_loop(self):
        c = self._compartments('A', 'B')
        pathway_junctions = {'p1': [Junctions(c['A'], c['B'], 1.0, 1.0, 1.0, voltage_clamp=0.01, resistance=1.0)],
                             'p2': [Junctions(c['A'], c['B'], 1.0, 1.0, 1.0, resistance=1.0)]}
        with pytest.raises(ValueError, match="clamp"):
            _prepare_network(pathway_junctions, None, ('A', 'B'))

    def test_raises_for_a_non_positive_resistance(self):
        c = self._compartments('A', 'B')
        with pytest.raises(ValueError, match="positive"):
            _prepare_network({'p': [Junctions(c['A'], c['B'], 1.0, 1.0, 1.0, resistance=0.0)]}, None, ('A', 'B'))

    def test_ladder_needs_its_column_resistances(self):
        compartments, pathway_junctions = build_scenario(TAL_STATE2_LADDER)
        with pytest.raises(ValueError, match="resistance"):
            run_simulation(compartments, pathway_junctions, TAL_STATE2_LADDER.settings, fixed_compartments=TAL_STATE2_LADDER.fixed_compartments)
