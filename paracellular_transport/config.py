"""Every hardcoded scientific/numeric value used by this package, in one place.

Contains a generic, segment-agnostic schema (``SimulationSettings``,
``CompartmentSpec``, ``JunctionSpec``, ``Pathway``, ``Scenario``) plus the
concrete data for the Thick Ascending Limb (TAL). A future nephron segment
(e.g. Proximal Tubule) would add its own set of module-level constants and
``Scenario`` instances here, reusing the same schema and the same
``engine.run_simulation`` loop.
"""
import dataclasses
import string
from dataclasses import dataclass
from scipy.constants import Avogadro, gas_constant, physical_constants


@dataclass(frozen=True)
class PhysicalConstants:
    """Universal physical constants used throughout the model."""
    R: float = gas_constant
    F: float = physical_constants["Faraday constant"][0]
    Avogadro: float = Avogadro


PHYSICAL_CONSTANTS = PhysicalConstants()


@dataclass(frozen=True)
class SimulationSettings:
    """Numeric parameters governing how a simulation is run.

    The ODE system is integrated with an adaptive stiff solver (BDF), which picks
    its own internal step sizes; these settings only say how long to simulate,
    where to record results, and how accurate the integration must be.

    Attributes:
        t_end: Total simulated time (arbitrary units, since permeabilities are relative).
        n_output_points: Number of evenly spaced times, from 0 to ``t_end``
            inclusive, at which results are recorded.
        temperature: Absolute temperature (K).
        rtol: Relative error tolerance of the ODE solver.
        atol: Absolute error tolerance of the ODE solver (concentration units).
    """
    t_end: float
    n_output_points: int
    temperature: float
    rtol: float = 1e-8
    atol: float = 1e-10


@dataclass(frozen=True)
class CompartmentSpec:
    """Initial state for one compartment in a scenario's chain.

    Attributes:
        name: Compartment label (e.g. 'A', 'B').
        na_conc: Initial Na+ concentration.
        cl_conc: Initial Cl- concentration.
        volume: Compartment volume (liters).
        mg_conc: Initial Mg2+ concentration.
    """
    name: str
    na_conc: float
    cl_conc: float
    volume: float
    mg_conc: float = 0.0


@dataclass(frozen=True)
class JunctionSpec:
    """One junction between two named compartments, within a pathway.

    Attributes:
        apical: Name of the apical-side compartment.
        basolateral: Name of the basolateral-side compartment.
        p_na: Na+ permeability.
        p_cl: Cl- permeability.
        p_mg: Mg2+ permeability.
        voltage_clamp: Optional fixed potential (volts) for this junction. With
            ``Scenario.flux_model='ghk'`` all junctions' clamps together fix the
            transepithelial potential instead (see ``engine._prepare_network``).
        resistance: Optional electrical resistance of this junction; overrides
            its pathway's ``resistance`` (see ``engine._prepare_network``).
    """
    apical: str
    basolateral: str
    p_na: float
    p_cl: float
    p_mg: float
    voltage_clamp: float | None = None
    resistance: float | None = None


@dataclass(frozen=True)
class Pathway:
    """One parallel wiring of a compartment chain with a single permeability profile.

    E.g. in a "parallel claudin" scenario, the same A-B-C-D chain is wired up
    twice — once entirely with Cldn10b permeabilities, once entirely with
    Cldn16/19 permeabilities — and each wiring is one ``Pathway``. A
    single-claudin or averaged-claudin scenario has just one ``Pathway``.

    Attributes:
        name: Pathway label (e.g. '10b', '16_19', 'avg').
        junctions: The junctions making up this pathway's chain.
        resistance: Electrical resistance of each of this pathway's junctions
            (unless a junction sets its own). Required whenever the compartment
            network has loops, e.g. two parallel pathways or vertical strands
            (see ``engine._prepare_network``); a single chain doesn't need one.
            Not used with ``Scenario.flux_model='ghk'``.
    """
    name: str
    junctions: tuple[JunctionSpec, ...]
    resistance: float | None = None


FLUX_MODELS = ('linear', 'ghk')


@dataclass(frozen=True)
class CellBattery:
    """The cells as one electrical branch between the two reservoirs, parallel to
    the junction: an EMF ``emf`` with a fixed conductance ``conductance``.

    Transcellular transport (NKCC2, apical K+ recycling, basolateral Cl- exit)
    makes the lumen positive and drives a current that loops through the cells and
    back through the junction, even in open circuit (Greger 1985; Frömter 1984
    calls it the "circular current"). With ``V`` the blood potential relative to
    the lumen, the branch carries ``conductance * (emf - V)`` from lumen to blood.
    ``conductance = 0`` is the open circuit; a very large one holds ``V`` at
    ``emf``, like a voltage clamp. Only used with ``Scenario.flux_model='ghk'``
    (see ``engine._prepare_network``).

    Attributes:
        emf: The cells' EMF (volts), in the sign convention of
            ``JunctionSpec.voltage_clamp``: blood relative to lumen, so negative
            = lumen-positive (e.g. -0.030 is 30 mV lumen-positive).
        conductance: The cells' conductance, in the units of
            ``engine.transepithelial_conductance``. Only meaningful relative to
            the junction's conductance (see ``RHO_CELL`` and
            ``engine.calibrate_cell_battery``).
    """
    emf: float
    conductance: float


@dataclass(frozen=True)
class Scenario:
    """A complete, ready-to-run simulation setup.

    Attributes:
        name: Human-readable scenario label.
        settings: Numeric simulation parameters.
        compartments: Initial compartment states, in chain order.
        pathways: ``Pathway``s sharing the same compartments; together their
            junctions form one electrical network.
        fixed_compartments: Names of compartments held constant (not updated)
            over time — the boundary reservoirs.
        ion_list: Ions to simulate.
        divalent: Whether to use the Mg2+-extended potential equation.
        flux_model: How ions move and how the potentials are found (one of
            ``FLUX_MODELS``; see ``engine._prepare_network``):

            * ``'linear'`` (default): the linear flux law
              (``physics.calculate_flux``), with every junction an EMF plus a
              fixed resistance in the network solve.
            * ``'ghk'``: GHK fluxes (``physics.ghk_flux``), with the compartment
              potentials chosen so that the ion fluxes carry no net charge into
              any compartment. No resistances are used, and voltage clamps act
              transepithelially.
        cell_battery: Optional ``CellBattery`` between the two fixed
            compartments (``'ghk'`` only, not together with voltage clamps).
            ``None`` (default): no cells, so the junction alone sets the
            transepithelial potential.
    """
    name: str
    settings: SimulationSettings
    compartments: tuple[CompartmentSpec, ...]
    pathways: tuple[Pathway, ...]
    fixed_compartments: tuple[str, ...] = ('A', 'D')
    ion_list: tuple[str, ...] = ('Na', 'Cl', 'Mg')
    divalent: bool = True
    flux_model: str = 'linear'
    cell_battery: CellBattery | None = None


# ============================================================================
# Thick Ascending Limb (TAL) data
# ============================================================================

# t_end is ~15x the slowest relaxation time constant of any TAL scenario (~94 for
# the 5-strand strand-order chains under 'linear'; see
# SteadyStateResult.slowest_time_constant), which brings every scenario within
# ~1e-6 of its steady state.
TAL_SETTINGS = SimulationSettings(t_end=1_500.0, n_output_points=1_501, temperature=310)

# Currently uniform across all TAL compartments -- compartments could be given
# different volumes independently, since each CompartmentSpec carries its own.
TAL_VOLUME = 8e-20

# ---- Permeabilities ----
# Permeability profile (p_na, p_cl, p_mg) of each claudin: measured paracellular
# permeabilities in 10^-6 cm/s (D. Guenzel, unpublished, received 2026-11), from
# the experiment that measured PCl, PNa and PMg together. It was run without
# HCO3-, so Cl- was the only anion, as in this model. Only ratios matter to the
# model, so the values are used as they are; Cldn19's PCl = 1 is the reference.
# Cldn19's PNa and PMg are probably overestimated: its cells also express a
# little endogenous Cldn16.
CLAUDIN_PROFILES = {
    '10b': (67.0, 6.6, 20.7),
    '16_19': (17.0, 7.8, 44.6),
    '19': (2.9, 1.0, 3.0),
}

# ---- Resistances for kidney tubule, DOI: 10.1016/j.kint.2017.08.029 (Fig. 4a) ----
# Only used by flux_model='linear'. None measured for Cldn19.
R_10B = 14.0
R_1619 = 19.0

CLAUDIN_RESISTANCES = {
    '10b': R_10B,
    '16_19': R_1619,
}

# ---- Voltage clamp (State 1 only) ----
V_CLAMP_STATE1 = -0.009  # V; represents the 5-13 mV lumen-positive potential, split evenly across the chain's junctions
# The measured TEP of isolated TAL segments (+3 to +10 mV, Greger 1985, Physiol Rev
# 65) comes from tubules with Ringer-type solution on both sides, so V_CLAMP_STATE1
# is also the target to which the cell battery is calibrated on the symmetric
# junction TAL_STATE1_SYMMETRIC (see engine.calibrate_cell_battery).

# ---- Cell battery (transcellular pathway, see CellBattery) ----
# rho = G_cell / G_junction. The paracellular shunt carries 70 % of the
# transepithelial conductance of TAL segments in symmetric Ringer (Greger 1985,
# Physiol Rev 65, p. 765), so rho = 0.3 / 0.7.
RHO_CELL = 0.43
# Plausible range of rho, for sweeps:
# - Lower end: furosemide raises the transepithelial resistance of rabbit cTAL by
#   27 % (Koeppen, Biagi & Giebisch 1983, Annu Rev Physiol 45). If that is the cell
#   path closing, the cells carry at least 1 - 1/1.27 = 21 % of the conductance:
#   rho >= 0.21 / 0.79 = 0.27.
# - Upper end: rabbit TAL, total conductance 46.5 mS/cm2 and tight-junction
#   conductance 21 mS/cm2 (both as quoted by Weinstein & Krahn 2010, Am J Physiol
#   Renal 298), so rho = (46.5 - 21) / 21 = 1.2. Assumption: the two values come
#   from different studies.
# Cross-check, not used: Weinstein & Krahn's membrane conductances (apical 12,
# basolateral ~24, junction 21 mS/cm2) give G_cell = 8 mS/cm2 in series, rho = 0.38.
RHO_CELL_RANGE = (0.27, 1.2)


# ---- Generic compartment-chain builders ----
# Each JunctionSpec in a pathway's chain represents one physical tight-junction
# (claudin) strand in series. A chain of n_strands strands has n_strands + 1
# compartments: the apical/luminal reservoir, n_strands - 1 interior
# "tight-junction compartment" pockets between strands, and the basolateral/
# plasma reservoir -- both reservoirs are the scenario's fixed_compartments.

def _chain_compartment_names(n_strands):
    """Compartment names for a chain of n_strands strands, e.g. ('A','B','C','D') for 3."""
    return tuple(string.ascii_uppercase[:n_strands + 1])


def _plasma_like_compartment(name):
    """A compartment at the shared plasma-like concentrations used for every TAL
    tj compartment and the basolateral reservoir."""
    return CompartmentSpec(name, na_conc=145, cl_conc=105, volume=TAL_VOLUME, mg_conc=0.5)


def _chain_compartments(n_strands, apical_na, apical_cl, apical_mg):
    """The apical reservoir at the given concentrations, followed by every remaining
    compartment (tj compartments + the basolateral reservoir) at the shared
    plasma-like concentrations used throughout the TAL scenarios."""
    names = _chain_compartment_names(n_strands)
    apical = CompartmentSpec(names[0], na_conc=apical_na, cl_conc=apical_cl, volume=TAL_VOLUME, mg_conc=apical_mg)
    rest = tuple(_plasma_like_compartment(name) for name in names[1:])
    return (apical,) + rest


def _chain_junctions(n_strands, p_na, p_cl, p_mg, voltage_clamp=None):
    """One JunctionSpec per consecutive compartment pair, all sharing the same permeabilities."""
    names = _chain_compartment_names(n_strands)
    return tuple(
        JunctionSpec(names[i], names[i + 1], p_na, p_cl, p_mg, voltage_clamp=voltage_clamp)
        for i in range(n_strands)
    )


def _averaged_profile(profiles):
    """Cldn10b and Cldn16/19 as one averaged claudin, as (p_na, p_cl, p_mg).

    Summed, not averaged: the averaged-claudin pathway is compared against
    Cldn10b + Cldn16/19 combined, i.e. 2x a single averaged claudin.
    """
    return tuple(a + b for a, b in zip(profiles['10b'], profiles['16_19']))


def cldn14_regulated_profiles(s, coupling=0.0, p_14_19=None, profiles=CLAUDIN_PROFILES) -> dict:
    """Permeability profiles after Cldn14 has replaced a fraction ``s`` of Cldn16.

    Cldn14 takes the place of Cldn16 in the Cldn19 copolymer (Van der Veen et al.
    2025), so a Cldn16/19 strand turns gradually into a Cldn14/19 strand. The
    replaced and the remaining parts lie side by side, so permeabilities mix
    linearly, per ion::

        P_16/19(s) = (1 - s) * P_16/19 + s * P_14/19
        P_10b(s)   = (1 - coupling * s) * P_10b

    ``coupling`` (lambda) is hypothetical: how much Cldn14 would also close
    Cldn10b if both claudins shared one strand. 0 is the TAL mosaic, where
    Cldn10b junctions hold no Cldn16/19 (Milatz et al. 2017) and stay untouched;
    1 means the two cannot be regulated independently.

    Pass the result as ``profiles`` to any TAL builder. With ``flux_model='ghk'``
    the strand conductance follows from these permeabilities, so no resistance
    needs adjusting. With ``'linear'`` the fixed resistances would have to become
    ``R / ((1 - s) + s * g)``, ``g`` being the Cldn14/19 : Cldn16/19 conductance ratio.

    Args:
        s: Fraction of Cldn16 replaced by Cldn14, 0 to 1.
        coupling: lambda, 0 to 1.
        p_14_19: Profile (p_na, p_cl, p_mg) of a Cldn14/19 strand. Default: the
            Cldn19 profile, an upper bound (Cldn14 is a barrier, and Cldn19's
            values are probably overestimated). ``(0, 0, 0)`` is the lower bound;
            a strand with all three permeabilities at 0 cannot be simulated.
        profiles: Permeability profile per claudin key (default ``CLAUDIN_PROFILES``).

    Returns:
        A copy of ``profiles`` with ``'10b'`` and ``'16_19'`` replaced.
    """
    if not 0 <= s <= 1:
        raise ValueError(f"s must be between 0 and 1, got {s}")
    if not 0 <= coupling <= 1:
        raise ValueError(f"coupling must be between 0 and 1, got {coupling}")
    if p_14_19 is None:
        p_14_19 = profiles['19']
    return {
        **profiles,
        '10b': tuple((1 - coupling * s) * p for p in profiles['10b']),
        '16_19': tuple((1 - s) * a + s * b for a, b in zip(profiles['16_19'], p_14_19)),
    }


# Every TAL builder takes ``profiles``, a dict like ``CLAUDIN_PROFILES`` (its
# default), so the same scenarios can be built with other permeabilities.

def _tal_state1(n_strands=3, profiles=CLAUDIN_PROFILES) -> Scenario:
    """Early/medullary TAL (mTAL): high luminal concentrations, voltage-clamped, Cldn10b only."""
    compartments = _chain_compartments(n_strands, apical_na=250, apical_cl=233, apical_mg=2.0)
    names = _chain_compartment_names(n_strands)
    # Voltage clamp of 9 mV on the whole chain, split evenly across its junctions
    # (active transcellular pump contribution).
    clamp = V_CLAMP_STATE1 / n_strands
    pathway = Pathway(name="10b", junctions=_chain_junctions(n_strands, *profiles['10b'], voltage_clamp=clamp))
    return Scenario(
        name=f"TAL State 1 (mTAL), {n_strands} strands",
        settings=TAL_SETTINGS,
        compartments=compartments,
        pathways=(pathway,),
        fixed_compartments=(names[0], names[-1]),
    )


def _tal_state1_symmetric(n_strands=3, profiles=CLAUDIN_PROFILES) -> Scenario:
    """The State 1 junction (Cldn10b only) with plasma-like solution on both sides,
    under ``'ghk'`` and without a clamp.

    The conditions under which the TAL's TEP and conductances were measured
    (isolated tubules with Ringer-type solution on both sides, Greger 1985), so it
    is the reference for calibrating the cell battery (see
    ``engine.calibrate_cell_battery``). With identical solutions everywhere the
    junction has no diffusion potential of its own: it is a plain conductor.
    """
    names = _chain_compartment_names(n_strands)
    return Scenario(
        name=f"TAL State 1 junction, symmetric plasma-like solutions, {n_strands} strands",
        settings=TAL_SETTINGS,
        compartments=tuple(_plasma_like_compartment(name) for name in names),
        pathways=(Pathway(name="10b", junctions=_chain_junctions(n_strands, *profiles['10b'])),),
        fixed_compartments=(names[0], names[-1]),
        flux_model='ghk',
    )


def with_cell_battery(scenario: Scenario, battery: CellBattery | None) -> Scenario:
    """A copy of ``scenario`` with the cells as ``battery`` (see ``CellBattery``).

    The battery replaces any voltage clamp (a clamp stands for the same cells, held
    at a fixed TEP), so every junction's ``voltage_clamp`` is removed, and the
    copy uses ``flux_model='ghk'``, the only flux model with a battery.

    Args:
        scenario: The scenario to copy.
        battery: The cell battery, or ``None`` for open circuit.

    Returns:
        A new ``Scenario``.
    """
    pathways = tuple(
        dataclasses.replace(p, junctions=tuple(dataclasses.replace(j, voltage_clamp=None) for j in p.junctions))
        for p in scenario.pathways
    )
    return dataclasses.replace(scenario, pathways=pathways, flux_model='ghk', cell_battery=battery)


def _tal_state2_parallel(n_strands=3, profiles=CLAUDIN_PROFILES) -> Scenario:
    """Late/cortical TAL (cTAL): dilute luminal concentrations, no clamp, Cldn10b + Cldn16/19 in parallel."""
    compartments = _chain_compartments(n_strands, apical_na=50, apical_cl=45, apical_mg=0.2)
    names = _chain_compartment_names(n_strands)
    # Neither pathway is clamped here -- both must be free to compute their own
    # equilibrium potential from their own permeabilities. engine.run_simulation
    # combines them into a shared voltage (resistance-weighted) fresh at every rate evaluation.
    pathway_10b = Pathway(name="10b", junctions=_chain_junctions(n_strands, *profiles['10b']), resistance=R_10B)
    pathway_1619 = Pathway(name="16_19", junctions=_chain_junctions(n_strands, *profiles['16_19']), resistance=R_1619)
    return Scenario(
        name=f"TAL State 2, parallel claudins (cTAL), {n_strands} strands",
        settings=TAL_SETTINGS,
        compartments=compartments,
        pathways=(pathway_10b, pathway_1619),
        fixed_compartments=(names[0], names[-1]),
    )


def _tal_state2_avg(n_strands=3, profiles=CLAUDIN_PROFILES) -> Scenario:
    """Late/cortical TAL (cTAL), single averaged claudin (double permeability) for comparison against parallel mode."""
    compartments = _chain_compartments(n_strands, apical_na=50, apical_cl=45, apical_mg=0.2)
    names = _chain_compartment_names(n_strands)
    pathway = Pathway(name="avg", junctions=_chain_junctions(n_strands, *_averaged_profile(profiles)))
    return Scenario(
        name=f"TAL State 2, averaged claudin (cTAL), {n_strands} strands",
        settings=TAL_SETTINGS,
        compartments=compartments,
        pathways=(pathway,),
        fixed_compartments=(names[0], names[-1]),
    )


def _tal_state2_strand_order(strand_order, profiles=CLAUDIN_PROFILES) -> Scenario:
    """Late/cortical TAL (cTAL) chain whose strands are individually Cldn10b,
    Cldn16/19 or another claudin, named apical-to-basolateral (lumen first).

    One pathway, not two: every strand position carries a single claudin, so
    there is no second parallel route to combine into a shared voltage. Compare
    orders of the *same composition* against each other to isolate the effect
    of arrangement alone.

    Args:
        strand_order: Claudin key per strand, apical to basolateral, e.g.
            ``('10b', '16_19', '10b')``. Keys index ``profiles``.
        profiles: Permeability profile per claudin key (default ``CLAUDIN_PROFILES``).

    Returns:
        The corresponding ``Scenario``.
    """
    n_strands = len(strand_order)
    compartments = _chain_compartments(n_strands, apical_na=50, apical_cl=45, apical_mg=0.2)
    names = _chain_compartment_names(n_strands)
    junctions = tuple(
        JunctionSpec(names[i], names[i + 1], *profiles[claudin])
        for i, claudin in enumerate(strand_order)
    )
    return Scenario(
        name=f"TAL State 2, strand order {' -> '.join(strand_order)}",
        settings=TAL_SETTINGS,
        compartments=compartments,
        pathways=(Pathway(name='chain', junctions=junctions),),
        fixed_compartments=(names[0], names[-1]),
    )


def tal_state2_network(column_claudins, n_strands=3, lateral_coupling=1.0, profiles=CLAUDIN_PROFILES) -> Scenario:
    """Late/cortical TAL (cTAL) tight junction as a strand *network*: horizontal
    strands in series plus vertical strands between neighbouring columns.

    Geometry (aligned grid; 3 strands, 2 columns shown)::

               lumen (A)
        ====================   strand 1
        |   B1    |   B2   |   row 1
        ====================   strand 2
        |   C1    |   C2   |   row 2
        ====================   strand 3
               blood (D)

    Each row of tj compartments lies between two consecutive horizontal strands, and
    vertical strand segments ("|" between B1/B2, C1/C2) separate neighbouring columns
    of a row. Every column is one claudin; its horizontal strand segments form one
    ``Pathway`` (``f"col{c}_{claudin}"``) with that claudin's resistance. The
    vertical segments form a ``'lateral'`` pathway. The lumen and blood reservoirs
    are shared by all columns, so the compartment graph has loops and the engine's
    nodal analysis is what makes its potentials consistent.

    ``lateral_coupling`` (kappa) scales how leaky a vertical segment is: it gets
    kappa times the mean permeability profile of the two columns it separates, and
    their mean resistance divided by kappa. kappa = 1 makes a vertical segment as
    permeable and conductive as a horizontal one (Tervonen et al. 2019 give every
    strand segment one per-length resistance; with square compartments the segments
    have equal length). kappa = 0 removes the vertical strands: each column is then a
    separate junction sharing only the two reservoirs, like the mosaic of
    Cldn10b-only and Cldn16/19 junctions in the TAL (Milatz et al. 2017).

    With the default ``flux_model='linear'``, kappa -> inf does *not* merge each row
    into one compartment (which would be ``TAL_STATE2_PARALLEL``). A junction's
    resistance and its permeabilities are independent parameters there, so a very
    permeable vertical strand still carries the loop current through its resistance
    and settles into a Donnan-like equilibrium instead: every ion at the same Nernst
    potential across it rather than equal concentrations on both sides. The
    vertical-strand results therefore also depend on the lateral resistance relative
    to the column resistances, which is a modelling choice, not a measured value.

    With ``flux_model='ghk'`` the resistances are not used and that artefact is
    gone. In this aligned grid every kappa, including 0, then gives the steady state
    of ``TAL_STATE2_PARALLEL`` and ``TAL_STATE2_AVG``: both columns settle at the
    same concentrations, so the vertical strands carry nothing. Vertical strands
    can only matter where neighbouring compartments differ, e.g. in a staggered
    geometry or with columns of different strand counts.

    Args:
        column_claudins: Claudin key per column, e.g. ``('10b', '16_19')``. Keys
            index ``profiles`` and ``CLAUDIN_RESISTANCES``. A claudin without a
            resistance there (e.g. ``'19'``) gets none, so with loops it needs
            ``flux_model='ghk'``.
        n_strands: Number of horizontal strands in series.
        lateral_coupling: kappa, >= 0.
        profiles: Permeability profile per claudin key (default ``CLAUDIN_PROFILES``).

    Returns:
        The corresponding ``Scenario``.
    """
    if lateral_coupling < 0:
        raise ValueError(f"lateral_coupling must be >= 0, got {lateral_coupling}")
    names = _chain_compartment_names(n_strands)
    lumen, rows, blood = names[0], names[1:-1], names[-1]

    def tj_compartment(row, col):
        return f"{row}{col + 1}"

    compartments = (
        (CompartmentSpec(lumen, na_conc=50, cl_conc=45, volume=TAL_VOLUME, mg_conc=0.2),)
        + tuple(_plasma_like_compartment(tj_compartment(row, col)) for row in rows for col in range(len(column_claudins)))
        + (_plasma_like_compartment(blood),)
    )

    pathways = []
    for col, claudin in enumerate(column_claudins):
        stack = (lumen,) + tuple(tj_compartment(row, col) for row in rows) + (blood,)
        junctions = tuple(JunctionSpec(stack[i], stack[i + 1], *profiles[claudin]) for i in range(n_strands))
        pathways.append(Pathway(name=f"col{col + 1}_{claudin}", junctions=junctions, resistance=CLAUDIN_RESISTANCES.get(claudin)))

    lateral = []
    if lateral_coupling > 0:
        for col, (left, right) in enumerate(zip(column_claudins, column_claudins[1:])):
            p_na, p_cl, p_mg = (lateral_coupling * (a + b) / 2 for a, b in zip(profiles[left], profiles[right]))
            resistances = (CLAUDIN_RESISTANCES.get(left), CLAUDIN_RESISTANCES.get(right))
            resistance = None if None in resistances else sum(resistances) / 2 / lateral_coupling
            lateral.extend(
                JunctionSpec(tj_compartment(row, col), tj_compartment(row, col + 1), p_na, p_cl, p_mg, resistance=resistance)
                for row in rows
            )
    if lateral:
        pathways.append(Pathway(name='lateral', junctions=tuple(lateral)))

    return Scenario(
        name=f"TAL State 2, strand network {' | '.join(column_claudins)}, {n_strands} strands, lateral coupling {lateral_coupling:g}",
        settings=TAL_SETTINGS,
        compartments=compartments,
        pathways=tuple(pathways),
        fixed_compartments=(lumen, blood),
    )


TAL_STATE1 = _tal_state1()
TAL_STATE1_SYMMETRIC = _tal_state1_symmetric()
TAL_STATE2_PARALLEL = _tal_state2_parallel()
TAL_STATE2_AVG = _tal_state2_avg()

TAL_STATE1_5_STRANDS = _tal_state1(n_strands=5)
TAL_STATE2_PARALLEL_5_STRANDS = _tal_state2_parallel(n_strands=5)
TAL_STATE2_AVG_5_STRANDS = _tal_state2_avg(n_strands=5)

# Same composition (3x Cldn10b, 2x Cldn16/19) in three different arrangements,
# so any difference between them is down to order alone. The first-named strand
# is the apical/luminal one; the last two are exact reversals of each other.
TAL_STATE2_ORDER_ALTERNATING = _tal_state2_strand_order(('10b', '16_19', '10b', '16_19', '10b'))
TAL_STATE2_ORDER_10B_FIRST = _tal_state2_strand_order(('10b', '10b', '10b', '16_19', '16_19'))
TAL_STATE2_ORDER_1619_FIRST = _tal_state2_strand_order(('16_19', '16_19', '10b', '10b', '10b'))

# Cldn10b column next to a Cldn16/19 column: with vertical strands between them
# (kappa = 1), and as two separate junctions sharing only lumen and blood (kappa = 0).
TAL_STATE2_LADDER = tal_state2_network(('10b', '16_19'), lateral_coupling=1.0)
TAL_STATE2_SEPARATE_JUNCTIONS = tal_state2_network(('10b', '16_19'), lateral_coupling=0.0)
