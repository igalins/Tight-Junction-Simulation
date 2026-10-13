"""Segment-agnostic simulation engine.

Builds live ``Compartment``/``Junctions`` objects from a ``config.Scenario``,
integrates the model's ODE system over time, solves for its steady state, and
records history. Nothing here is specific to any nephron segment — a future
segment (e.g. Proximal Tubule) is added purely by defining a new ``Scenario``
in ``config.py``; the engine does not change.

The model is one ODE system, ``dc/dt = rate(c)``, with one equation per ion in
every non-fixed compartment. ``_rates`` evaluates its right-hand side, and every
solver here (time integration, root-finding, the stability check) uses that one
implementation via ``_rate_function``.
"""
import dataclasses
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from .config import PHYSICAL_CONSTANTS, PhysicalConstants, Scenario, SimulationSettings
from .models import Compartment, Junctions
from .physics import shared_voltage


@dataclass
class SimulationResult:
    """Recorded output of a ``run_simulation`` call.

    Attributes:
        time_axis: Simulation time at each recorded output point (arbitrary units).
        concentration_history: compartment name -> ion -> list of concentrations over time.
        flow_history: pathway name -> junction key ("A->B") -> ion -> list of
            ions transported per unit time (positive = apical to basolateral).
        potential_history: pathway name -> junction key -> list of membrane potentials (mV) over time.
    """
    time_axis: list = field(default_factory=list)
    concentration_history: dict = field(default_factory=dict)
    flow_history: dict = field(default_factory=dict)
    potential_history: dict = field(default_factory=dict)


@dataclass
class SteadyStateResult:
    """Result of a ``find_steady_state`` call.

    Attributes:
        concentrations: compartment name -> ion -> concentration at the solved
            state (includes fixed compartments, held at their initial values).
        success: Whether the underlying root-finder reports convergence.
        message: The root-finder's own status message.
        rates: compartment name -> ion -> d(concentration)/dt at the solved
            state, for every non-fixed compartment -- how fast each
            concentration is still drifting there. Exactly 0 at a true fixed
            point; see ``find_steady_state``'s docstring for how to read
            this when it isn't exactly 0.
        max_abs_rate: max(abs(rate)) across every non-fixed compartment/ion --
            a single at-a-glance convergence summary, in the same
            concentration-per-time units as the compartments themselves.
        eigenvalues: Eigenvalues of the ODE system's Jacobian at the solved
            state. Each is one relaxation mode of the system.
        stable: Whether every eigenvalue has a negative real part, i.e. the
            system is pulled back to this state after a small disturbance.
            Only a stable steady state is one the tissue can actually settle in.
        slowest_time_constant: ``1 / min|Re(eigenvalue)|`` -- the time scale of
            the slowest relaxation mode, which sets how long a simulation must
            run to reach this state (roughly 15x this value to get within
            1e-6 of it). ``inf`` if the state is not stable.
        method: ``"root"`` if root-finding from the given concentrations
            converged directly, ``"ode+root"`` if it failed and the
            ODE-relaxation fallback was needed (see ``find_steady_state``).
    """
    concentrations: dict
    success: bool
    message: str
    rates: dict
    max_abs_rate: float
    eigenvalues: np.ndarray
    stable: bool
    slowest_time_constant: float
    method: str


@dataclass
class MixingCurve:
    """Transepithelial potential as a function of the permeability mixing fraction
    ``alpha``, plus the specific points the averaged and parallel scenarios occupy.

    See ``permeability_mixing_curve`` for how these are produced and what
    ``alpha`` means. All potentials are transepithelial (summed over the chain)
    and in mV, in the same sign convention ``run_simulation`` records.

    Attributes:
        alphas: The mixing fractions sampled, from 0 to 1.
        potentials: The Goldman-family potential at each alpha -- the curve.
        chord: Straight-line interpolation between the two endpoint potentials,
            i.e. what mixing WOULD give if the potential were linear in alpha.
        label_a: Name of the pathway at alpha = 1.
        label_b: Name of the pathway at alpha = 0.
        u_a: Potential of pathway A alone (alpha = 1).
        u_b: Potential of pathway B alone (alpha = 0).
        alpha_shared: The chord position the parallel scenario's
            resistance-weighted shared voltage corresponds to,
            ``R_b / (R_a + R_b)``.
        u_shared: The parallel scenario's shared voltage -- ``chord`` at ``alpha_shared``.
        u_averaged: The averaged-claudin scenario's potential -- the *curve* at alpha = 0.5.
        u_chord_half: The chord at alpha = 0.5, i.e. the naive "simple average
            of the two potentials" reference both other points are measured against.
        curvature_gap: ``u_averaged - u_chord_half`` -- how far the curve bulges
            off its own chord. This is the nonlinearity of the Goldman-family
            equation itself.
        weighting_shift: ``u_shared - u_chord_half`` -- how far the resistance
            weighting moves the parallel scenario along the chord, away from a
            simple 50/50 average.
        net_gap: ``u_averaged - u_shared`` -- the observed averaged-vs-parallel
            difference, equal to ``curvature_gap - weighting_shift``.
    """
    alphas: list
    potentials: list
    chord: list
    label_a: str
    label_b: str
    u_a: float
    u_b: float
    alpha_shared: float
    u_shared: float
    u_averaged: float
    u_chord_half: float
    curvature_gap: float
    weighting_shift: float
    net_gap: float


def permeability_mixing_curve(
    scenario: Scenario,
    concentrations=None,
    n_points=201,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
) -> MixingCurve:
    """Trace the transepithelial potential as the two pathways' permeabilities are
    blended, to show why the averaged-claudin scenario and the parallel scenario
    disagree.

    Defines a mixing fraction ``alpha`` that interpolates the permeabilities of
    the scenario's two pathways -- ``P(alpha) = alpha * P_a + (1 - alpha) * P_b``,
    so alpha = 0 is pathway B alone and alpha = 1 is pathway A alone -- and
    evaluates the model's own potential equation along it. Both competing
    scenarios then sit on this single axis:

    * The **averaged-claudin** scenario is the *curve* at alpha = 0.5. Its config
      sums the two pathways' permeabilities rather than averaging them, but the
      Goldman-family potential is scale-invariant in permeability (scaling every
      P by the same factor leaves the potential unchanged), so summed and mean
      permeabilities give an identical potential.
    * The **parallel** scenario is the *chord* at ``alpha_shared``, because
      ``physics.shared_voltage`` is a linear resistance-weighted blend of the two
      pathways' separately-computed potentials.

    The averaged-vs-parallel difference therefore splits into two independent
    causes, both returned: ``curvature_gap`` (the curve is not its own chord)
    and ``weighting_shift`` (the resistances do not weight the two pathways
    50/50).

    Evaluates both scenarios at one shared set of concentrations, which isolates
    the permeability nonlinearity from the separate, much smaller fact that the
    two scenarios settle at slightly different steady states.

    Args:
        scenario: A two-pathway scenario with resistances on both pathways,
            e.g. ``config.TAL_STATE2_PARALLEL``.
        concentrations: compartment name -> ion -> concentration to evaluate at.
            Defaults to the scenario's initial concentrations; pass a
            ``SteadyStateResult.concentrations`` to evaluate at steady state
            instead.
        n_points: Number of alpha samples across [0, 1].
        constants: Physical constants (R, F, Avogadro).

    Returns:
        A ``MixingCurve``.

    Raises:
        ValueError: If ``scenario`` does not have exactly 2 pathways, or either
            pathway is missing a resistance.
    """
    if len(scenario.pathways) != 2:
        raise ValueError(
            f"permeability_mixing_curve compares exactly 2 pathways, got "
            f"{len(scenario.pathways)}: {[p.name for p in scenario.pathways]}"
        )
    pathway_a, pathway_b = scenario.pathways
    if pathway_a.resistance is None or pathway_b.resistance is None:
        raise ValueError(
            f"Both pathways need a resistance to locate the parallel scenario on the "
            f"chord, got {pathway_a.name}={pathway_a.resistance}, {pathway_b.name}={pathway_b.resistance}"
        )

    R, F, T = constants.R, constants.F, scenario.settings.temperature

    if concentrations is None:
        concentrations = {
            c.name: {'Na': c.na_conc, 'Cl': c.cl_conc, 'Mg': c.mg_conc}
            for c in scenario.compartments
        }
    volumes = {c.name: c.volume for c in scenario.compartments}

    compartments = {
        name: Compartment(name, conc['Na'], conc['Cl'], volume=volumes[name], mg_conc=conc['Mg'])
        for name, conc in concentrations.items()
    }
    # One live junction per position in the chain; its permeabilities are
    # overwritten per alpha, so the potential comes from the same
    # Junctions.calculate_potentials the simulation loop uses.
    chain = [
        (Junctions(compartments[spec_a.apical], compartments[spec_a.basolateral], 0.0, 0.0, 0.0), spec_a, spec_b)
        for spec_a, spec_b in zip(pathway_a.junctions, pathway_b.junctions)
    ]

    def transepithelial_at(alpha):
        total = 0.0
        for junction, spec_a, spec_b in chain:
            junction.permeabilities = {
                'Na': alpha * spec_a.p_na + (1 - alpha) * spec_b.p_na,
                'Cl': alpha * spec_a.p_cl + (1 - alpha) * spec_b.p_cl,
                'Mg': alpha * spec_a.p_mg + (1 - alpha) * spec_b.p_mg,
            }
            total += -junction.calculate_potentials(R, T, F, divalent=scenario.divalent) * 1000
        return total

    alphas = np.linspace(0.0, 1.0, n_points).tolist()
    potentials = [transepithelial_at(alpha) for alpha in alphas]

    u_b, u_a = transepithelial_at(0.0), transepithelial_at(1.0)
    chord = [u_b + alpha * (u_a - u_b) for alpha in alphas]

    u_shared = shared_voltage(u_a, u_b, pathway_a.resistance, pathway_b.resistance)
    u_averaged = transepithelial_at(0.5)
    u_chord_half = 0.5 * (u_a + u_b)

    return MixingCurve(
        alphas=alphas,
        potentials=potentials,
        chord=chord,
        label_a=pathway_a.name,
        label_b=pathway_b.name,
        u_a=u_a,
        u_b=u_b,
        alpha_shared=pathway_b.resistance / (pathway_a.resistance + pathway_b.resistance),
        u_shared=u_shared,
        u_averaged=u_averaged,
        u_chord_half=u_chord_half,
        curvature_gap=u_averaged - u_chord_half,
        weighting_shift=u_shared - u_chord_half,
        net_gap=u_averaged - u_shared,
    )


def build_scenario(scenario: Scenario):
    """Instantiate live ``Compartment``/``Junctions`` objects from a ``Scenario``'s frozen specs.

    Args:
        scenario: The scenario to build.

    Returns:
        A tuple ``(compartments, pathway_junctions)``:
            compartments: dict of compartment name -> ``Compartment``.
            pathway_junctions: dict of pathway name -> list of ``Junctions``, in chain order.
    """
    compartments = {
        c.name: Compartment(c.name, c.na_conc, c.cl_conc, volume=c.volume, mg_conc=c.mg_conc)
        for c in scenario.compartments
    }

    pathway_junctions = {}
    for pathway in scenario.pathways:
        junctions = [
            Junctions(
                compartments[j.apical],
                compartments[j.basolateral],
                j.p_na, j.p_cl, j.p_mg,
                voltage_clamp=j.voltage_clamp,
            )
            for j in pathway.junctions
        ]
        pathway_junctions[pathway.name] = junctions

    return compartments, pathway_junctions


def _prepare_pathways(pathway_junctions, pathway_resistances):
    """Validate the pathway count/resistances once, and pre-extract everything the
    per-instant shared-voltage combination needs.

    Called once by ``run_simulation`` and ``find_steady_state`` before their
    solvers start, so the count/resistance validation and the per-pathway
    lookups aren't redone on every one of the solvers' many rate evaluations.

    Args:
        pathway_junctions: dict of pathway name -> list of ``Junctions`` (1 or 2 entries).
        pathway_resistances: dict of pathway name -> resistance; required
            when ``pathway_junctions`` has exactly 2 entries.

    Returns:
        A dict with key ``'two_pathway'`` (bool); when ``True``, also has
        ``'junctions_1'``, ``'junctions_2'``, ``'R1'``, ``'R2'``.

    Raises:
        ValueError: If ``pathway_junctions`` has neither 1 nor 2 entries, or
            (with 2 entries) a resistance is missing for either pathway.
            ``shared_voltage`` is a pairwise combination and does not
            generalize past 2 pathways.
    """
    pathway_names = list(pathway_junctions.keys())
    if len(pathway_names) not in (1, 2):
        raise ValueError(
            f"run_simulation supports 1 or 2 pathways (shared_voltage is a pairwise "
            f"combination), got {len(pathway_names)}: {pathway_names}"
        )

    if len(pathway_names) == 1:
        return {'two_pathway': False}

    if pathway_resistances is None or any(name not in pathway_resistances for name in pathway_names):
        raise ValueError(
            f"pathway_resistances must include a resistance for every pathway "
            f"when combining 2 pathways, got pathways {pathway_names} and "
            f"pathway_resistances={pathway_resistances}"
        )
    name_1, name_2 = pathway_names
    return {
        'two_pathway': True,
        'junctions_1': pathway_junctions[name_1],
        'junctions_2': pathway_junctions[name_2],
        'R1': pathway_resistances[name_1],
        'R2': pathway_resistances[name_2],
    }


def _rates(compartments, pathway_junctions, prepared, R, T, F, ion_list, divalent, avogadro):
    """Evaluate the model's physics at the compartments' current concentrations:
    the rate of change of every concentration (the right-hand side of the ODE
    system), plus each junction's membrane potential and ion transport rate.

    Args:
        compartments: dict of compartment name -> ``Compartment``.
        pathway_junctions: dict of pathway name -> list of ``Junctions``.
        prepared: This pathway setup, from ``_prepare_pathways``.
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.
        ion_list: Ion keys to process, e.g. ('Na', 'Cl', 'Mg').
        divalent: Whether to use the Mg2+-extended potential equation.
        avogadro: Avogadro constant.

    Returns:
        A tuple ``(rates, potentials, flows)``:
            rates: compartment name -> ion -> d(concentration)/dt. Also filled
                for fixed compartments; callers ignore those entries.
            potentials: pathway name -> junction key -> membrane potential (mV).
            flows: pathway name -> junction key -> ion -> ions transported per
                unit time (positive = apical to basolateral).
    """
    rates = {name: {ion: 0.0 for ion in ion_list} for name in compartments}
    potentials = {name: {} for name in pathway_junctions}
    flows = {name: {} for name in pathway_junctions}

    # Combine both pathways' independently-computed potentials into one shared
    # voltage, then clamp both to it. Resetting voltage_clamp to None first is
    # required: calculate_potentials() early-returns self.voltage_clamp when set,
    # so without the reset this would just replay the PREVIOUS instant's shared
    # voltage instead of recomputing from the current live concentrations.
    if prepared['two_pathway']:
        for j1, j2 in zip(prepared['junctions_1'], prepared['junctions_2']):
            j1.voltage_clamp = None
            j2.voltage_clamp = None
            U1 = j1.calculate_potentials(R, T, F, divalent=divalent)
            U2 = j2.calculate_potentials(R, T, F, divalent=divalent)

            U_k = shared_voltage(U1, U2, prepared['R1'], prepared['R2'])
            j1.voltage_clamp = U_k
            j2.voltage_clamp = U_k

    for name, junctions in pathway_junctions.items():
        for j in junctions:
            key = f"{j.apical.name}->{j.basolateral.name}"
            membrane_pot = j.calculate_potentials(R, T, F, divalent=divalent)
            potentials[name][key] = -membrane_pot * 1000
            # calculate_fluxes returns the ion count moved during dt; with dt=1 that is ions per unit time.
            transport = j.calculate_fluxes(R, T, F, ion_list, membrane_pot, dt=1.0)
            flows[name][key] = transport
            for ion, ions_per_time in transport.items():
                rates[j.apical.name][ion] -= ions_per_time / (avogadro * j.apical.volume)
                rates[j.basolateral.name][ion] += ions_per_time / (avogadro * j.basolateral.volume)

    return rates, potentials, flows


def _free_variables(compartments, fixed_compartments, ion_list):
    """The ODE system's unknowns, in a fixed order: one (compartment, ion) pair per
    ion in every non-fixed compartment."""
    return [(name, ion) for name in compartments if name not in fixed_compartments for ion in ion_list]


def _set_concentrations(compartments, free_vars, c):
    """Write a concentration vector (ordered like ``free_vars``) into the live compartments."""
    for (name, ion), value in zip(free_vars, c):
        compartments[name].concentrations[ion] = value


def _rate_function(compartments, pathway_junctions, prepared, free_vars, R, T, F, ion_list, divalent, avogadro):
    """Build the model's ODE right-hand side as a plain vector function, ``rate(c) -> dc/dt``.

    This is the single implementation of the physics that every solver uses: the
    time integrator in ``run_simulation``, the root-finder and its ODE fallback in
    ``find_steady_state``, and the Jacobian for the stability check. ``c`` and the
    returned rates are ordered like ``free_vars``. Calling it writes ``c`` into the
    live compartments.
    """
    def rate(c):
        _set_concentrations(compartments, free_vars, c)
        rates, _, _ = _rates(compartments, pathway_junctions, prepared, R, T, F, ion_list, divalent, avogadro)
        return np.array([rates[name][ion] for name, ion in free_vars])

    return rate


def _jacobian(rate, c, rel_step=1e-7):
    """Forward-difference Jacobian d(rate)/d(c) at ``c``, leaving the compartments at ``c``."""
    f0 = rate(c)
    jac = np.empty((len(c), len(c)))
    for k in range(len(c)):
        shifted = c.copy()
        h = rel_step * c[k]
        shifted[k] += h
        jac[:, k] = (rate(shifted) - f0) / h
    rate(c)
    return jac


def _relax_towards_steady_state(rate, c0, rtol, atol, relative_rate_tol=1e-6, t_max=1e7):
    """Integrate the ODE system in time from ``c0`` until every concentration changes
    by less than ``relative_rate_tol`` of itself per unit time, and return that state.

    The fallback for when root-finding from ``c0`` fails (circuit simulators call this
    pseudo-transient analysis): following the physical trajectory reliably reaches the
    neighbourhood of a stable steady state, from where root-finding converges.
    """
    def settled(t, c):
        return np.max(np.abs(rate(c)) / c) - relative_rate_tol

    settled.terminal = True
    settled.direction = -1
    sol = solve_ivp(lambda t, c: rate(c), (0.0, t_max), c0, method="BDF", rtol=rtol, atol=atol, events=settled)
    return sol.y[:, -1]


def run_simulation(
    compartments,
    pathway_junctions,
    settings: SimulationSettings,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
    ion_list=('Na', 'Cl', 'Mg'),
    divalent=True,
    fixed_compartments=('A', 'D'),
    pathway_resistances=None,
) -> SimulationResult:
    """Integrate the paracellular-transport ODE system over time and record its history.

    The ODE system ``dc/dt = rate(c)`` is solved with ``scipy.integrate.solve_ivp``
    using BDF, an implicit adaptive method for stiff systems. It chooses its own
    internal step sizes (small while concentrations change fast, large once they
    settle) and keeps the error within ``settings.rtol``/``settings.atol``. Results
    are recorded at ``settings.n_output_points`` evenly spaced times from 0 to
    ``settings.t_end``.

    Supports 1 or 2 parallel pathways sharing the same compartments. With 2
    pathways, their potentials are recombined into one shared voltage at every
    rate evaluation via ``physics.shared_voltage`` and both pathways' junctions
    are clamped to it, reflecting the physical constraint that two parallel
    routes between the same two compartments must share one boundary
    voltage. With 1 pathway, no combination step happens (this also covers
    a single voltage-clamped pathway, since its junctions simply keep
    returning their fixed clamp value).

    Args:
        compartments: dict of compartment name -> ``Compartment``, e.g. from
            ``build_scenario``. Mutated in place: every compartment ends up
            holding its concentrations at ``t_end``.
        pathway_junctions: dict of pathway name -> list of ``Junctions`` (1 or 2 entries).
        settings: Numeric simulation parameters (t_end, n_output_points,
            temperature, solver tolerances).
        constants: Physical constants (R, F, Avogadro).
        ion_list: Ions to simulate.
        divalent: Whether to use the Mg2+-extended potential equation.
        fixed_compartments: Names of compartments held constant (boundary
            reservoirs, e.g. the luminal and blood sides).
        pathway_resistances: dict of pathway name -> resistance; required
            when ``pathway_junctions`` has exactly 2 entries.

    Returns:
        A ``SimulationResult`` with the recorded histories.

    Raises:
        ValueError: If ``pathway_junctions`` has neither 1 nor 2 entries, or
            (with 2 entries) a resistance is missing for either pathway.
            ``shared_voltage`` is a pairwise combination and does not
            generalize past 2 pathways.
        RuntimeError: If the ODE solver fails.
    """
    prepared = _prepare_pathways(pathway_junctions, pathway_resistances)
    R, F, T = constants.R, constants.F, settings.temperature
    free_vars = _free_variables(compartments, fixed_compartments, ion_list)
    rate = _rate_function(compartments, pathway_junctions, prepared, free_vars, R, T, F, ion_list, divalent, constants.Avogadro)

    time_axis = np.linspace(0.0, settings.t_end, settings.n_output_points)
    c0 = np.array([compartments[name].concentrations[ion] for name, ion in free_vars])

    if free_vars and settings.t_end > 0:
        sol = solve_ivp(
            lambda t, c: rate(c), (0.0, settings.t_end), c0,
            method="BDF", t_eval=time_axis, rtol=settings.rtol, atol=settings.atol,
        )
        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")
        trajectory = sol.y.T
    else:
        trajectory = np.tile(c0, (len(time_axis), 1))

    flow_history = {
        name: {f"{j.apical.name}->{j.basolateral.name}": {ion: [] for ion in ion_list} for j in junctions}
        for name, junctions in pathway_junctions.items()
    }
    potential_history = {
        name: {f"{j.apical.name}->{j.basolateral.name}": [] for j in junctions}
        for name, junctions in pathway_junctions.items()
    }
    concentration_history = {name: {ion: [] for ion in ion_list} for name in compartments}

    # Potentials and flows aren't part of the ODE state, so they are recomputed
    # from the solved concentrations at each recorded time.
    for c in trajectory:
        _set_concentrations(compartments, free_vars, c)
        for name, comp in compartments.items():
            for ion in ion_list:
                concentration_history[name][ion].append(comp.concentrations[ion])

        _, potentials, flows = _rates(compartments, pathway_junctions, prepared, R, T, F, ion_list, divalent, constants.Avogadro)

        for name, junction_potentials in potentials.items():
            for key, val in junction_potentials.items():
                potential_history[name][key].append(val)
        for name, junction_flows in flows.items():
            for key, ion_rates in junction_flows.items():
                for ion, ions_per_time in ion_rates.items():
                    flow_history[name][key][ion].append(ions_per_time)

    return SimulationResult(
        time_axis=time_axis.tolist(),
        concentration_history=concentration_history,
        flow_history=flow_history,
        potential_history=potential_history,
    )


def run_scenario(scenario: Scenario) -> SimulationResult:
    """Build and run a ``Scenario`` in one call — the main entry point for notebooks/tests.

    Args:
        scenario: The scenario to run.

    Returns:
        The resulting ``SimulationResult``.
    """
    compartments, pathway_junctions = build_scenario(scenario)
    pathway_resistances = (
        {p.name: p.resistance for p in scenario.pathways} if len(scenario.pathways) == 2 else None
    )
    return run_simulation(
        compartments,
        pathway_junctions,
        scenario.settings,
        ion_list=scenario.ion_list,
        divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments,
        pathway_resistances=pathway_resistances,
    )


def with_simulation_time(scenario: Scenario, t_end: float, n_output_points: int | None = None) -> Scenario:
    """A copy of ``scenario`` simulated up to a different ``t_end``.

    Useful for checking how far a run of a given length is from steady state
    (see ``steady_state_gap``) without hand-writing the nested
    ``dataclasses.replace`` needed to reach ``settings`` through two frozen
    dataclasses.

    Args:
        scenario: The scenario to copy.
        t_end: The new total simulated time.
        n_output_points: The new number of recorded times; keeps the
            scenario's own value if ``None``.

    Returns:
        A new ``Scenario``, identical to ``scenario`` except for its settings.
    """
    settings = dataclasses.replace(scenario.settings, t_end=t_end)
    if n_output_points is not None:
        settings = dataclasses.replace(settings, n_output_points=n_output_points)
    return dataclasses.replace(scenario, settings=settings)


def find_steady_state(
    compartments,
    pathway_junctions,
    settings: SimulationSettings,
    constants: PhysicalConstants = PHYSICAL_CONSTANTS,
    ion_list=('Na', 'Cl', 'Mg'),
    divalent=True,
    fixed_compartments=('A', 'D'),
    pathway_resistances=None,
    method="hybr",
) -> SteadyStateResult:
    """Solve directly for the fixed point of the model (d(concentration)/dt = 0 for
    every non-fixed compartment/ion), and check that it is stable.

    Three stages:

    1. **Root-finding** (``scipy.optimize.root``) from the compartments' current
       concentrations. This is the fast, precise primary method.
    2. **ODE fallback**, only if root-finding fails: integrate the ODE system in
       time until it has nearly settled, then root-find again from there (the
       pseudo-transient analysis circuit simulators use). Following the physical
       trajectory reliably reaches a stable steady state's neighbourhood even
       when the initial guess is poor.
    3. **Stability check**: the eigenvalues of the Jacobian at the solution.
       Root-finding alone only guarantees *a* solution of rate = 0, which could
       be one the system is pushed away from; all-negative eigenvalues confirm
       it is an attractor the tissue would actually settle in.

    Uses the same rate function as ``run_simulation`` (``_rate_function``), so the
    fixed point found here is a fixed point of exactly the model that is
    integrated over time, not a separately-reimplemented approximation of it.

    Root-finding works in log-concentration space (the root-finder's free
    variables are ``log(concentration)``, exponentiated back before every physics
    evaluation): ``scipy.optimize.root`` is unconstrained and would otherwise be
    free to try negative trial concentrations, which ``nernst_equation`` rejects
    outright. Working in log-space keeps every trial value positive.

    Warns (``RuntimeWarning``) if no converged solution was found, or if the
    solution is not stable, so a bad steady state is never returned silently.

    Args:
        compartments: dict of compartment name -> ``Compartment``, e.g. from
            ``build_scenario``. Mutated in place: every compartment ends up
            holding its solved concentrations (or, if the solver fails to
            converge, its last-tried ones).
        pathway_junctions: dict of pathway name -> list of ``Junctions`` (1 or 2 entries).
        settings: Numeric simulation parameters -- ``temperature`` affects the
            physics; ``rtol``/``atol`` are used by the ODE fallback.
        constants: Physical constants (R, F, Avogadro).
        ion_list: Ions to solve for.
        divalent: Whether to use the Mg2+-extended potential equation.
        fixed_compartments: Names of compartments excluded from the solve
            (boundary reservoirs, held fixed at their current concentrations).
        pathway_resistances: dict of pathway name -> resistance; required
            when ``pathway_junctions`` has exactly 2 entries.
        method: ``scipy.optimize.root`` method.

    Returns:
        A ``SteadyStateResult``.

    Raises:
        ValueError: Same conditions as ``run_simulation`` (pathway count/resistances).
    """
    prepared = _prepare_pathways(pathway_junctions, pathway_resistances)
    R, F, T = constants.R, constants.F, settings.temperature
    free_vars = _free_variables(compartments, fixed_compartments, ion_list)
    rate = _rate_function(compartments, pathway_junctions, prepared, free_vars, R, T, F, ion_list, divalent, constants.Avogadro)
    c0 = np.array([compartments[name].concentrations[ion] for name, ion in free_vars])

    # scipy's default xtol (~1.5e-8) can stop with residual rates around 1e-6; 1e-12
    # costs a few extra evaluations and brings them to ~1e-10 or below.
    root_options = {"xtol": 1e-12} if method in ("hybr", "lm") else {}

    def root_find_from(c_start):
        sol = root(lambda log_c: rate(np.exp(log_c)), np.log(c_start), method=method, options=root_options)
        return sol, np.exp(sol.x)

    sol, c = root_find_from(c0)
    used = "root"
    if not sol.success:
        sol, c = root_find_from(_relax_towards_steady_state(rate, c0, settings.rtol, settings.atol))
        used = "ode+root"

    eigenvalues = np.linalg.eigvals(_jacobian(rate, c))
    stable = bool(np.all(eigenvalues.real < 0))
    slowest_time_constant = float(1.0 / np.min(np.abs(eigenvalues.real))) if stable else float("inf")

    # rate(c) also leaves every compartment holding the solved (or, on failure, last-tried) concentrations.
    residual = rate(c)

    if not sol.success:
        warnings.warn(f"find_steady_state did not converge ({sol.message}); returned concentrations are not a steady state.", RuntimeWarning)
    elif not stable:
        warnings.warn("find_steady_state found an UNSTABLE steady state (a Jacobian eigenvalue has a non-negative real part); the system would not settle there.", RuntimeWarning)

    rates = {}
    for (name, ion), value in zip(free_vars, residual):
        rates.setdefault(name, {})[ion] = float(value)

    return SteadyStateResult(
        concentrations={name: dict(comp.concentrations) for name, comp in compartments.items()},
        success=bool(sol.success),
        message=sol.message,
        rates=rates,
        max_abs_rate=float(np.max(np.abs(residual))) if len(residual) else 0.0,
        eigenvalues=eigenvalues,
        stable=stable,
        slowest_time_constant=slowest_time_constant,
        method=used,
    )


def steady_state_for_scenario(scenario: Scenario, method="hybr") -> SteadyStateResult:
    """Build and solve a ``Scenario`` for its steady state in one call.

    Args:
        scenario: The scenario to solve.
        method: ``scipy.optimize.root`` method.

    Returns:
        The resulting ``SteadyStateResult``.
    """
    compartments, pathway_junctions = build_scenario(scenario)
    pathway_resistances = (
        {p.name: p.resistance for p in scenario.pathways} if len(scenario.pathways) == 2 else None
    )
    return find_steady_state(
        compartments,
        pathway_junctions,
        scenario.settings,
        ion_list=scenario.ion_list,
        divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments,
        pathway_resistances=pathway_resistances,
        method=method,
    )


def steady_state_gap(result: SimulationResult, steady: SteadyStateResult, fixed_compartments):
    """How far a forward ``run_simulation``/``run_scenario`` result's recorded
    trajectory is from a ``find_steady_state``/``steady_state_for_scenario``
    solution, at every recorded time.

    Since ``result`` already records every compartment's concentration at
    every output time, this answers "was ``t_end`` long enough?" for any
    simulation time up to ``result``'s own ``t_end`` by simply indexing into
    the returned lists at the matching ``result.time_axis`` position --
    without needing to re-run the simulation for each candidate time.
    To check a time *beyond* what ``result`` already covers, run a longer
    simulation first (e.g. via ``with_simulation_time``).

    Args:
        result: A ``SimulationResult``, e.g. from ``run_scenario``.
        steady: The corresponding ``SteadyStateResult`` for the same
            scenario (``t_end`` doesn't affect where the true steady state
            is, so this can come from a ``find_steady_state`` call with any
            ``settings``).
        fixed_compartments: Names of compartments to exclude -- the boundary
            reservoirs, held constant, have no meaningful "distance to
            steady state" since they never change.

    Returns:
        A tuple ``(gap_per_variable, max_gap_over_time)``:
            gap_per_variable: (compartment name, ion) -> list of relative
                distances (``abs(value - steady_value) / steady_value``) at
                each recorded time.
            max_gap_over_time: list of the largest gap across every
                compartment/ion, at each recorded time -- the single
                worst-converged quantity at each point in time.
    """
    free_vars = [
        (name, ion)
        for name, ions in result.concentration_history.items()
        if name not in fixed_compartments
        for ion in ions
    ]

    gap_per_variable = {}
    for name, ion in free_vars:
        steady_value = steady.concentrations[name][ion]
        gap_per_variable[(name, ion)] = [
            abs(value - steady_value) / steady_value for value in result.concentration_history[name][ion]
        ]

    max_gap_over_time = [max(gap_per_variable[key][t] for key in free_vars) for t in range(len(result.time_axis))]

    return gap_per_variable, max_gap_over_time


def transepithelial_potential(potential_history_for_one_pathway):
    """Sum one pathway's per-junction potentials into a transepithelial value at each recorded time.

    Args:
        potential_history_for_one_pathway: dict of junction key -> list of
            potentials, e.g. ``result.potential_history['10b']``.

    Returns:
        A list summing all junctions' potentials at each recorded time. Works for
        any chain length/order, not just a specific A->B->C->D layout.
    """
    return [sum(values) for values in zip(*potential_history_for_one_pathway.values())]
