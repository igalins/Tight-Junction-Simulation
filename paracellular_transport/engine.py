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

Electrically, the junctions of all pathways form one network whose nodes are the
compartments; nodal analysis gives every compartment one potential (see
``_prepare_network``). This is what allows compartment graphs with loops, e.g.
vertical strands between neighbouring tj compartments. ``Scenario.flux_model``
picks the transport model: ``'linear'`` (linear flux law, fixed resistances) or
``'ghk'`` (GHK fluxes, potentials that conserve every compartment's net charge).
"""
import dataclasses
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import lu_factor, lu_solve, null_space
from scipy.optimize import root

from .config import FLUX_MODELS, PHYSICAL_CONSTANTS, PhysicalConstants, Scenario, SimulationSettings
from .models import Compartment, Junctions
from .physics import ghk_flux, ghk_flux_derivative, ion_valence, shared_voltage


@dataclass
class SimulationResult:
    """Recorded output of a ``run_simulation`` call.

    Attributes:
        time_axis: Simulation time at each recorded output point (arbitrary units).
        concentration_history: compartment name -> ion -> list of concentrations over time.
        flow_history: pathway name -> junction key ("A->B") -> ion -> list of
            ions transported per unit time (positive = apical to basolateral).
        potential_history: pathway name -> junction key -> list of membrane potentials (mV) over time.
        compartment_potential_history: compartment name -> list of the luminal
            reservoir's potential relative to that compartment (mV) over time,
            from the network solve. For the basolateral reservoir this is the
            transepithelial potential (lumen-positive > 0), for any network; for a
            chain it equals ``transepithelial_potential`` of its pathway.
    """
    time_axis: list = field(default_factory=list)
    concentration_history: dict = field(default_factory=dict)
    flow_history: dict = field(default_factory=dict)
    potential_history: dict = field(default_factory=dict)
    compartment_potential_history: dict = field(default_factory=dict)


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
            state. Each is one relaxation mode of the system. For
            flux_model='ghk', of the system at fixed net charges (the conserved
            charges' zero eigenvalues are left out).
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

    Only meaningful for ``flux_model='linear'``. With 'ghk', parallel junctions
    act exactly like one junction with their summed permeabilities, so the
    averaged and parallel scenarios coincide and there is no gap to explain.

    Raises:
        ValueError: If ``scenario`` does not use flux_model='linear', does not
            have exactly 2 pathways, or either pathway is missing a resistance.
    """
    if scenario.flux_model != "linear":
        raise ValueError(
            f"permeability_mixing_curve explains the averaged-vs-parallel gap of flux_model='linear'; "
            f"with flux_model={scenario.flux_model!r} the two scenarios coincide"
        )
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
                resistance=j.resistance,
            )
            for j in pathway.junctions
        ]
        pathway_junctions[pathway.name] = junctions

    return compartments, pathway_junctions


def _prepare_network(pathway_junctions, pathway_resistances, fixed_compartments, flux_model="linear", ion_list=('Na', 'Cl', 'Mg')):
    """Set up the nodal analysis that gives every compartment one electrical potential.

    The junctions of all pathways form one electrical network whose nodes are the
    compartments. How the potentials follow from it depends on ``flux_model``.

    **flux_model='linear'.** Each junction is a Thevenin branch: an EMF ``U0`` (its own
    Goldman-family potential, ``Junctions.calculate_potentials``) in series with a
    resistance ``R``, so the current through it is ``I = g * (U0 - V)`` with
    ``g = 1/R`` and ``V`` the voltage across it. Kirchhoff's current law at every
    compartment (no charge piles up anywhere) then fixes the compartment
    potentials ``phi``::

        (A^T diag(g) A) phi = A^T (g * U0),      V = A phi

    ``A`` is the junction-by-compartment incidence matrix: -1 at a junction's apical
    side, +1 at its basolateral side. Because every junction voltage is a difference
    of two compartment potentials, the voltages automatically sum to zero around
    every closed loop (Kirchhoff's voltage law). Junction potentials computed one
    junction at a time don't do that once the network has loops, e.g. from vertical
    strands or from reservoirs shared by separate chains.

    The first fixed compartment (the luminal reservoir) is the ground, ``phi = 0``.
    Every other compartment, including the basolateral reservoir, carries no net
    current: the open-circuit condition under which a transepithelial potential is
    measured.

    Two cases reduce to the earlier one-junction-at-a-time approach:

    * A loop-free network (a single chain): every branch current is zero, so each
      junction keeps exactly its own potential ``U0``, whatever the resistances.
      Resistances are therefore optional there (missing ones are set to 1), and
      voltage-clamped junctions, which just return their clamp as ``U0``, keep it.
    * Parallel junctions between the same two compartments: the voltage is
      Millman's ``sum(U0/R) / sum(1/R)``, for two branches ``physics.shared_voltage``.

    ``A^T diag(g) A`` only depends on the resistances, so it is LU-factorised once
    here; each of the solvers' many rate evaluations then costs one back-substitution.

    The current ``g * (U0 - V)`` used here is not the charge the junction's ions
    carry (``physics.calculate_flux`` follows from the permeabilities, ``R`` is an
    independent input), so compartments can gain or lose net charge.

    **flux_model='ghk'.** Ions move by ``physics.ghk_flux``, and the potentials are
    the ones at which those ion fluxes carry no net charge into any compartment::

        A^T I(A phi) = 0,      I_e = sum over ions of z * ghk_flux   (charge flux of junction e)

    Every compartment's net charge is therefore conserved. ``I`` is nonlinear in the
    voltages, so ``_charge_balanced_voltages`` solves this with Newton's method, and
    each Newton step is the nodal analysis above with ``g`` the junctions' slope
    conductances ``-dI/dV``, taken from the GHK fluxes. No resistances are used.
    For a loop-free network every junction keeps its own Goldman-family potential,
    because that is exactly where its GHK fluxes carry zero net charge. Parallel
    junctions between the same compartments then act exactly like one junction
    with their summed permeabilities.

    Voltage clamps under 'ghk' act transepithelially. Every junction must then be
    clamped, and the network must be loop-free. The clamps fix the reservoirs'
    potentials (for a chain, the blood side sits at the sum of the clamps), and the
    tj compartments' potentials are again set by charge conservation. A clamp on
    each strand would need a current source inside the tight junction, but the
    pump that the clamp stands for drives current across the cells, between lumen
    and blood.

    Args:
        pathway_junctions: dict of pathway name -> list of ``Junctions``.
        pathway_resistances: dict of pathway name -> resistance, used for every
            junction of that pathway that doesn't set its own ``resistance``. May
            be ``None``. Ignored for flux_model='ghk'.
        fixed_compartments: Names of the boundary reservoirs; the first one present
            in the network is the ground.
        flux_model: ``'linear'`` or ``'ghk'`` (see ``config.Scenario``).
        ion_list: Ions to simulate (used by flux_model='ghk').

    Returns:
        A dict with ``'entries'`` (list of (pathway name, ``Junctions``), in
        ``pathway_junctions`` order), ``'nodes'`` (compartment names),
        ``'ground'`` (the ground compartment's name), ``'incidence'``,
        ``'free'`` (indices of the non-ground nodes), ``'incidence_free'`` and
        ``'flux_model'``. For 'linear' also ``'conductances'`` and ``'lu'``. For
        'ghk' also ``'ions'``, ``'valences'``, ``'ghk_permeabilities'``
        (junction x ion, times the junction's mean compartment volume),
        ``'fixed_potentials'`` (volts, per node; only the entries in
        ``'unknown'`` are solved for) and ``'unknown'``.

    Raises:
        ValueError: If ``flux_model`` is unknown; there are no junctions; the
            compartments don't form one connected network; the network has loops
            and a junction has a voltage clamp (an ideal voltage source inside a
            loop would need modified nodal analysis); for 'linear', the network
            has loops and a junction has no resistance, or a non-positive one;
            for 'ghk', only some junctions are clamped.
    """
    if flux_model not in FLUX_MODELS:
        raise ValueError(f"flux_model must be one of {FLUX_MODELS}, got {flux_model!r}")
    entries = [(name, j) for name, junctions in pathway_junctions.items() for j in junctions]
    if not entries:
        raise ValueError(f"The compartment network needs at least one junction, got pathways {list(pathway_junctions)}")

    nodes = list(dict.fromkeys(c.name for _, j in entries for c in (j.apical, j.basolateral)))
    index = {name: k for k, name in enumerate(nodes)}
    incidence = np.zeros((len(entries), len(nodes)))
    neighbours = {name: set() for name in nodes}
    for e, (_, j) in enumerate(entries):
        incidence[e, index[j.apical.name]] = -1.0
        incidence[e, index[j.basolateral.name]] = 1.0
        neighbours[j.apical.name].add(j.basolateral.name)
        neighbours[j.basolateral.name].add(j.apical.name)

    reached, frontier = {nodes[0]}, [nodes[0]]
    while frontier:
        new = neighbours[frontier.pop()] - reached
        reached |= new
        frontier.extend(new)
    if len(reached) != len(nodes):
        raise ValueError(
            f"The compartments must form one connected network, but "
            f"{sorted(set(nodes) - reached)} are not connected to {nodes[0]}"
        )

    def key(j):
        return f"{j.apical.name}->{j.basolateral.name}"

    # Number of independent loops of a connected graph (its cyclomatic number).
    n_loops = len(entries) - len(nodes) + 1
    pathway_resistances = pathway_resistances or {}
    resistances = [j.resistance if j.resistance is not None else pathway_resistances.get(name) for name, j in entries]
    clamped = [f"{name} {key(j)}" for name, j in entries if j.voltage_clamp is not None]

    if n_loops > 0:
        missing = [f"{name} {key(j)}" for (name, j), r in zip(entries, resistances) if r is None]
        if missing and flux_model == "linear":
            raise ValueError(
                f"The compartment network has {n_loops} loop(s), so every junction needs a "
                f"resistance (its own, or its pathway's via pathway_resistances); missing for {missing}"
            )
        if clamped:
            raise ValueError(f"Voltage-clamped junctions are only supported in loop-free networks, got {clamped}")

    ground = next((name for name in fixed_compartments if name in index), nodes[0])
    free = np.array([k for k, name in enumerate(nodes) if name != ground])
    incidence_free = incidence[:, free]
    network = {
        'entries': entries,
        'nodes': nodes,
        'ground': ground,
        'incidence': incidence,
        'free': free,
        'incidence_free': incidence_free,
        'flux_model': flux_model,
    }

    if flux_model == "linear":
        resistances = np.array([1.0 if r is None else r for r in resistances], dtype=float)
        if np.any(resistances <= 0):
            raise ValueError(f"Junction resistances must be positive, got {resistances.tolist()}")
        conductances = 1.0 / resistances
        network['conductances'] = conductances
        network['lu'] = lu_factor(incidence_free.T @ (conductances[:, None] * incidence_free))
        return network

    fixed_potentials = np.zeros(len(nodes))
    known = [index[ground]]
    if clamped:
        if len(clamped) != len(entries):
            raise ValueError(
                f"With flux_model='ghk' a voltage clamp acts across the whole epithelium, so either "
                f"every junction or none must be clamped; clamped: {clamped}, not clamped: "
                f"{[f'{name} {key(j)}' for name, j in entries if j.voltage_clamp is None]}"
            )
        # Loop-free (checked above), so the clamps fix every potential relative to the
        # ground; only the reservoirs keep theirs.
        clamps = np.array([j.voltage_clamp for _, j in entries], dtype=float)
        fixed_potentials[free] = np.linalg.solve(incidence_free, clamps)
        known = [index[name] for name in fixed_compartments if name in index]
    unknown = np.array([k for k in range(len(nodes)) if k not in known], dtype=int)
    fixed_potentials[unknown] = 0.0

    network.update(
        ions=tuple(ion_list),
        valences=np.array([ion_valence(ion) for ion in ion_list], dtype=float),
        # Same mean volume as Junctions.calculate_ghk_fluxes, so the charge balance is
        # one of ion amounts, not concentrations.
        ghk_permeabilities=np.array([
            [j.permeabilities[ion] * (j.apical.volume + j.basolateral.volume) / 2 for ion in ion_list]
            for _, j in entries
        ]),
        fixed_potentials=fixed_potentials,
        unknown=unknown,
    )
    return network


def _junction_voltages(network, R, T, F, divalent):
    """Solve the compartment network (see ``_prepare_network``) at the current concentrations.

    Returns:
        A tuple ``(voltages, phi)``: the voltage across each junction (volts,
        ordered like ``network['entries']``, in the sign convention of
        ``Junctions.calculate_potentials``), and each compartment's potential
        relative to the ground (volts, ordered like ``network['nodes']``).
    """
    if network['flux_model'] == "ghk":
        return _charge_balanced_voltages(network, R, T, F, divalent)
    emfs = np.array([j.calculate_potentials(R, T, F, divalent=divalent) for _, j in network['entries']])
    phi = np.zeros(len(network['nodes']))
    phi[network['free']] = lu_solve(network['lu'], network['incidence_free'].T @ (network['conductances'] * emfs))
    return network['incidence'] @ phi, phi


def _charge_balanced_voltages(network, R, T, F, divalent, tol=1e-12, max_iterations=50):
    """flux_model='ghk': the compartment potentials at which the junctions' GHK ion
    fluxes carry no net charge into any compartment (see ``_prepare_network``).

    Newton's method on the charge balance ``A^T I(A phi) = 0``. Its Jacobian is
    ``-(A^T diag(g) A)`` with ``g`` the junctions' slope conductances, so every
    Newton step is a nodal analysis. The start is one such nodal analysis with
    every junction at its own Goldman-family potential, which already solves a
    loop-free network exactly. Steps are capped at 2 RT/F and halved until the
    largest charge imbalance shrinks, which keeps Newton safe far from the solution.

    Converged when the largest charge imbalance is below ``tol`` times the charge
    flux that the largest slope conductance carries per RT/F volts.

    Returns:
        A tuple ``(voltages, phi)``, as from ``_junction_voltages``.

    Raises:
        RuntimeError: If Newton's method does not converge.
    """
    entries, incidence, unknown = network['entries'], network['incidence'], network['unknown']
    phi = network['fixed_potentials'].copy()
    if not len(unknown):
        return incidence @ phi, phi

    ions, valences, permeabilities = network['ions'], network['valences'], network['ghk_permeabilities']
    conc_apical = np.array([[j.apical.concentrations[ion] for ion in ions] for _, j in entries])
    conc_basolateral = np.array([[j.basolateral.concentrations[ion] for ion in ions] for _, j in entries])
    incidence_unknown = incidence[:, unknown]
    thermal = R * T / F

    def charge_currents(voltages):
        """Each junction's net charge flux (apical to basolateral) and slope conductance."""
        args = (permeabilities, valences, conc_apical, conc_basolateral, voltages[:, None], R, T, F)
        return ghk_flux(*args) @ valences, -(ghk_flux_derivative(*args) @ valences)

    def nodal_solve(conductances, rhs):
        return np.linalg.solve(incidence_unknown.T @ (conductances[:, None] * incidence_unknown), rhs)

    emfs = np.array([j.calculate_potentials(R, T, F, divalent=divalent) for _, j in entries])
    _, conductances = charge_currents(emfs)
    phi[unknown] = nodal_solve(conductances, incidence_unknown.T @ (conductances * (emfs - incidence @ phi)))

    def imbalance(phi):
        currents, conductances = charge_currents(incidence @ phi)
        return incidence_unknown.T @ currents, conductances

    inflow, conductances = imbalance(phi)
    for _ in range(max_iterations):
        worst = np.max(np.abs(inflow))
        if worst <= tol * thermal * np.max(conductances):
            return incidence @ phi, phi
        step = nodal_solve(conductances, inflow)
        step *= min(1.0, 2 * thermal / np.max(np.abs(step)))
        for _ in range(40):
            trial = phi.copy()
            trial[unknown] += step
            trial_inflow, trial_conductances = imbalance(trial)
            if np.max(np.abs(trial_inflow)) < worst:
                break
            step /= 2
        phi, inflow, conductances = trial, trial_inflow, trial_conductances
    raise RuntimeError(
        f"flux_model='ghk': no charge-balanced potentials found after {max_iterations} Newton steps "
        f"(largest charge imbalance {np.max(np.abs(inflow)):.3e})"
    )


def _rates(compartments, pathway_junctions, network, R, T, F, ion_list, divalent, avogadro):
    """Evaluate the model's physics at the compartments' current concentrations:
    the rate of change of every concentration (the right-hand side of the ODE
    system), plus each junction's membrane potential and ion transport rate.

    Args:
        compartments: dict of compartment name -> ``Compartment``.
        pathway_junctions: dict of pathway name -> list of ``Junctions``.
        network: The compartment network, from ``_prepare_network``.
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.
        ion_list: Ion keys to process, e.g. ('Na', 'Cl', 'Mg').
        divalent: Whether to use the Mg2+-extended potential equation.
        avogadro: Avogadro constant.

    Returns:
        A tuple ``(rates, potentials, flows, compartment_potentials)``:
            rates: compartment name -> ion -> d(concentration)/dt. Also filled
                for fixed compartments; callers ignore those entries.
            potentials: pathway name -> junction key -> membrane potential (mV).
            flows: pathway name -> junction key -> ion -> ions transported per
                unit time (positive = apical to basolateral).
            compartment_potentials: compartment name -> the ground (luminal
                reservoir) potential relative to that compartment (mV), in the
                same sign convention as ``potentials``.
    """
    rates = {name: {ion: 0.0 for ion in ion_list} for name in compartments}
    potentials = {name: {} for name in pathway_junctions}
    flows = {name: {} for name in pathway_junctions}

    # One potential per compartment for the whole network, so that the junction
    # voltages satisfy Kirchhoff's laws even when the compartments form loops.
    voltages, phi = _junction_voltages(network, R, T, F, divalent)
    compartment_potentials = {name: -value * 1000 for name, value in zip(network['nodes'], phi)}
    ghk = network['flux_model'] == "ghk"

    for (name, j), membrane_pot in zip(network['entries'], voltages):
        key = f"{j.apical.name}->{j.basolateral.name}"
        potentials[name][key] = -membrane_pot * 1000
        # Both return the ion count moved during dt; with dt=1 that is ions per unit time.
        if ghk:
            transport = j.calculate_ghk_fluxes(R, T, F, ion_list, membrane_pot, dt=1.0)
        else:
            transport = j.calculate_fluxes(R, T, F, ion_list, membrane_pot, dt=1.0)
        flows[name][key] = transport
        for ion, ions_per_time in transport.items():
            rates[j.apical.name][ion] -= ions_per_time / (avogadro * j.apical.volume)
            rates[j.basolateral.name][ion] += ions_per_time / (avogadro * j.basolateral.volume)

    return rates, potentials, flows, compartment_potentials


def _free_variables(compartments, fixed_compartments, ion_list):
    """The ODE system's unknowns, in a fixed order: one (compartment, ion) pair per
    ion in every non-fixed compartment."""
    return [(name, ion) for name in compartments if name not in fixed_compartments for ion in ion_list]


def _net_charge_matrix(free_vars):
    """One row per non-fixed compartment: its net charge, sum of z * concentration,
    as a linear function of the concentration vector (ordered like ``free_vars``).

    With flux_model='ghk' the potentials keep every one of these constant in time,
    so ``_net_charge_matrix(free_vars) @ rate(c) == 0`` for every ``c``."""
    names = list(dict.fromkeys(name for name, _ in free_vars))
    matrix = np.zeros((len(names), len(free_vars)))
    for k, (name, ion) in enumerate(free_vars):
        matrix[names.index(name), k] = ion_valence(ion)
    return matrix


def _set_concentrations(compartments, free_vars, c):
    """Write a concentration vector (ordered like ``free_vars``) into the live compartments."""
    for (name, ion), value in zip(free_vars, c):
        compartments[name].concentrations[ion] = value


def _rate_function(compartments, pathway_junctions, network, free_vars, R, T, F, ion_list, divalent, avogadro):
    """Build the model's ODE right-hand side as a plain vector function, ``rate(c) -> dc/dt``.

    This is the single implementation of the physics that every solver uses: the
    time integrator in ``run_simulation``, the root-finder and its ODE fallback in
    ``find_steady_state``, and the Jacobian for the stability check. ``c`` and the
    returned rates are ordered like ``free_vars``. Calling it writes ``c`` into the
    live compartments.
    """
    def rate(c):
        _set_concentrations(compartments, free_vars, c)
        rates, _, _, _ = _rates(compartments, pathway_junctions, network, R, T, F, ion_list, divalent, avogadro)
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
    flux_model="linear",
) -> SimulationResult:
    """Integrate the paracellular-transport ODE system over time and record its history.

    The ODE system ``dc/dt = rate(c)`` is solved with ``scipy.integrate.solve_ivp``
    using BDF, an implicit adaptive method for stiff systems. It chooses its own
    internal step sizes (small while concentrations change fast, large once they
    settle) and keeps the error within ``settings.rtol``/``settings.atol``. Results
    are recorded at ``settings.n_output_points`` evenly spaced times from 0 to
    ``settings.t_end``.

    The junctions of all pathways form one electrical network over the shared
    compartments, solved at every rate evaluation by nodal analysis (see
    ``_prepare_network``): every compartment gets one potential, and each
    junction's voltage is the difference between its two compartments. With
    ``flux_model='linear'``, a single chain keeps every junction at its own
    Goldman-family potential (or its voltage clamp); two parallel pathways get
    the resistance-weighted shared voltage of ``physics.shared_voltage``; and
    networks with loops, such as vertical strands, are handled too. With
    ``flux_model='ghk'``, ions move by GHK fluxes, and the potentials are the
    ones at which no compartment gains net charge.

    Args:
        compartments: dict of compartment name -> ``Compartment``, e.g. from
            ``build_scenario``. Mutated in place: every compartment ends up
            holding its concentrations at ``t_end``.
        pathway_junctions: dict of pathway name -> list of ``Junctions``.
        settings: Numeric simulation parameters (t_end, n_output_points,
            temperature, solver tolerances).
        constants: Physical constants (R, F, Avogadro).
        ion_list: Ions to simulate.
        divalent: Whether to use the Mg2+-extended potential equation.
        fixed_compartments: Names of compartments held constant (boundary
            reservoirs, e.g. the luminal and blood sides). The first one is the
            electrical ground.
        pathway_resistances: dict of pathway name -> resistance, for junctions
            without their own ``resistance``; needed whenever the network has
            loops (e.g. 2 parallel pathways) and ``flux_model='linear'``.
        flux_model: ``'linear'`` or ``'ghk'`` (see ``config.Scenario``).

    Returns:
        A ``SimulationResult`` with the recorded histories.

    Raises:
        ValueError: If the network is invalid (see ``_prepare_network``), e.g. it
            has loops and a resistance is missing.
        RuntimeError: If the ODE solver fails, or (for 'ghk') the potential solve.
    """
    network = _prepare_network(pathway_junctions, pathway_resistances, fixed_compartments, flux_model, ion_list)
    R, F, T = constants.R, constants.F, settings.temperature
    free_vars = _free_variables(compartments, fixed_compartments, ion_list)
    rate = _rate_function(compartments, pathway_junctions, network, free_vars, R, T, F, ion_list, divalent, constants.Avogadro)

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
    compartment_potential_history = {name: [] for name in network['nodes']}

    # Potentials and flows aren't part of the ODE state, so they are recomputed
    # from the solved concentrations at each recorded time.
    for c in trajectory:
        _set_concentrations(compartments, free_vars, c)
        for name, comp in compartments.items():
            for ion in ion_list:
                concentration_history[name][ion].append(comp.concentrations[ion])

        _, potentials, flows, compartment_potentials = _rates(compartments, pathway_junctions, network, R, T, F, ion_list, divalent, constants.Avogadro)

        for name, junction_potentials in potentials.items():
            for key, val in junction_potentials.items():
                potential_history[name][key].append(val)
        for name, junction_flows in flows.items():
            for key, ion_rates in junction_flows.items():
                for ion, ions_per_time in ion_rates.items():
                    flow_history[name][key][ion].append(ions_per_time)
        for name, val in compartment_potentials.items():
            compartment_potential_history[name].append(val)

    return SimulationResult(
        time_axis=time_axis.tolist(),
        concentration_history=concentration_history,
        flow_history=flow_history,
        potential_history=potential_history,
        compartment_potential_history=compartment_potential_history,
    )


def run_scenario(scenario: Scenario) -> SimulationResult:
    """Build and run a ``Scenario`` in one call — the main entry point for notebooks/tests.

    Args:
        scenario: The scenario to run.

    Returns:
        The resulting ``SimulationResult``.
    """
    compartments, pathway_junctions = build_scenario(scenario)
    pathway_resistances = {p.name: p.resistance for p in scenario.pathways if p.resistance is not None}
    return run_simulation(
        compartments,
        pathway_junctions,
        scenario.settings,
        ion_list=scenario.ion_list,
        divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments,
        pathway_resistances=pathway_resistances,
        flux_model=scenario.flux_model,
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
    flux_model="linear",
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

    With ``flux_model='ghk'`` every non-fixed compartment keeps its net charge
    (sum of z * concentration) for ever, so there is one steady state per set of
    net charges. Root-finding then solves for the one with the compartments'
    current net charges, which is the one a time course started from them reaches.
    The stability check and ``slowest_time_constant`` leave out the zero
    eigenvalues of those conserved charges.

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
        pathway_junctions: dict of pathway name -> list of ``Junctions``.
        settings: Numeric simulation parameters -- ``temperature`` affects the
            physics; ``rtol``/``atol`` are used by the ODE fallback.
        constants: Physical constants (R, F, Avogadro).
        ion_list: Ions to solve for.
        divalent: Whether to use the Mg2+-extended potential equation.
        fixed_compartments: Names of compartments excluded from the solve
            (boundary reservoirs, held fixed at their current concentrations).
        pathway_resistances: dict of pathway name -> resistance, for junctions
            without their own ``resistance``; needed whenever the network has
            loops (e.g. 2 parallel pathways) and ``flux_model='linear'``.
        method: ``scipy.optimize.root`` method.
        flux_model: ``'linear'`` or ``'ghk'`` (see ``config.Scenario``).

    Returns:
        A ``SteadyStateResult``.

    Raises:
        ValueError: Same conditions as ``run_simulation`` (invalid network).
    """
    network = _prepare_network(pathway_junctions, pathway_resistances, fixed_compartments, flux_model, ion_list)
    R, F, T = constants.R, constants.F, settings.temperature
    free_vars = _free_variables(compartments, fixed_compartments, ion_list)
    rate = _rate_function(compartments, pathway_junctions, network, free_vars, R, T, F, ion_list, divalent, constants.Avogadro)
    c0 = np.array([compartments[name].concentrations[ion] for name, ion in free_vars])

    # scipy's default xtol (~1.5e-8) can stop with residual rates around 1e-6; 1e-12
    # costs a few extra evaluations and brings them to ~1e-10 or below.
    root_options = {"xtol": 1e-12} if method in ("hybr", "lm") else {}

    if flux_model == "ghk":
        # Every non-fixed compartment keeps its net charge, so the steady states form
        # a family, one per set of net charges, and rate(c) = 0 has redundant rows.
        # Solve instead for the steady state with the initial net charges: rate = 0
        # along the directions that keep the charges (the null space ``tangent``),
        # plus the charge conditions themselves.
        charge_matrix = _net_charge_matrix(free_vars)
        tangent = null_space(charge_matrix)
        initial_charges = charge_matrix @ c0

        def equations(log_c):
            c = np.exp(log_c)
            return np.concatenate([tangent.T @ rate(c), charge_matrix @ c - initial_charges])
    else:
        tangent = None

        def equations(log_c):
            return rate(np.exp(log_c))

    def root_find_from(c_start):
        sol = root(equations, np.log(c_start), method=method, options=root_options)
        return sol, np.exp(sol.x)

    sol, c = root_find_from(c0)
    used = "root"
    if not sol.success:
        sol, c = root_find_from(_relax_towards_steady_state(rate, c0, settings.rtol, settings.atol))
        used = "ode+root"

    jacobian = _jacobian(rate, c)
    if tangent is not None:
        # Drop the zero eigenvalues of the conserved net charges: only disturbances
        # that keep them can relax at all.
        jacobian = tangent.T @ jacobian @ tangent
    eigenvalues = np.linalg.eigvals(jacobian)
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
    pathway_resistances = {p.name: p.resistance for p in scenario.pathways if p.resistance is not None}
    return find_steady_state(
        compartments,
        pathway_junctions,
        scenario.settings,
        ion_list=scenario.ion_list,
        divalent=scenario.divalent,
        fixed_compartments=scenario.fixed_compartments,
        pathway_resistances=pathway_resistances,
        method=method,
        flux_model=scenario.flux_model,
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
