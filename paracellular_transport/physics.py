"""Electrodiffusion equations for paracellular ion transport across a tight junction.

All functions here are pure (no shared state) and segment-agnostic: they operate
on plain numbers and ``Compartment`` objects, with no knowledge of any specific
nephron segment or scenario.
"""
import math

import numpy as np
from scipy.constants import Avogadro as _AVOGADRO


def nernst_equation(R, T, F, z, conc_apical, conc_basolateral, ion_name):
    """Equilibrium (Nernst) potential for one ion across a boundary.

    Args:
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.
        z: Ion valence (e.g. +1 for Na+, -1 for Cl-, +2 for Mg2+).
        conc_apical: Concentration on the apical side.
        conc_basolateral: Concentration on the basolateral side.
        ion_name: Ion label, used only for the error message.

    Returns:
        The Nernst potential in volts.

    Raises:
        ValueError: If either concentration is non-positive (the log is undefined).
    """
    if conc_apical <= 0 or conc_basolateral <= 0:
        raise ValueError(
            f"Non-positive concentration for {ion_name}: "
            f"conc_apical={conc_apical:.6f}, conc_basolateral={conc_basolateral:.6f}"
        )

    return ((R * T) / (F * z)) * math.log(conc_apical / conc_basolateral)


def goldmann_equation(R, T, F, P_Na, P_Cl, na_apical, cl_apical, na_basolateral, cl_basolateral):
    """Goldman-Hodgkin-Katz membrane potential for monovalent ions (Na+, Cl-) only.

    For Na+, a positive result means a positive flux (apical to
    basolateral); for Cl-, a positive result means a negative flux
    (basolateral to apical).

    Args:
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.
        P_Na: Na+ permeability.
        P_Cl: Cl- permeability.
        na_apical: Apical Na+ concentration.
        cl_apical: Apical Cl- concentration.
        na_basolateral: Basolateral Na+ concentration.
        cl_basolateral: Basolateral Cl- concentration.

    Returns:
        The membrane potential in volts.
    """
    epsilon = 1e-15  # avoids a division-by-zero when all permeabilities/concentrations are 0
    numerator = (P_Na * na_apical) + (P_Cl * cl_basolateral) + epsilon
    denominator = (P_Na * na_basolateral) + (P_Cl * cl_apical) + epsilon

    return (R * T / F) * math.log(numerator / denominator)


def divalent_membrane_potential(P_Mg, P_Na, P_Cl, a_Mg_bl, a_Mg_ap, a_Na_bl, a_Na_ap, a_Cl_bl, a_Cl_ap, R, T, F):
    """Membrane potential for a junction that also carries a divalent cation (Mg2+).

    Quadratic-equation extension of the Goldman equation to include Mg2+. Only
    the "+sqrt" root of the quadratic is physical here; the "-sqrt" root causes
    a math domain error for physiological inputs and is not used.

    Note the argument order is deliberately (basolateral, apical) per ion —
    the OPPOSITE of ``goldmann_equation``'s (apical, basolateral) order. This
    is existing, verified behavior; callers must transpose arguments
    accordingly (see ``Junctions.calculate_potentials``).

    Args:
        P_Mg: Mg2+ permeability.
        P_Na: Na+ permeability.
        P_Cl: Cl- permeability.
        a_Mg_bl: Basolateral Mg2+ concentration.
        a_Mg_ap: Apical Mg2+ concentration.
        a_Na_bl: Basolateral Na+ concentration.
        a_Na_ap: Apical Na+ concentration.
        a_Cl_bl: Basolateral Cl- concentration.
        a_Cl_ap: Apical Cl- concentration.
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.

    Returns:
        The membrane potential in volts.
    """
    u = math.log((np.sqrt((P_Na * a_Na_bl - P_Na * a_Na_ap - P_Cl * a_Cl_bl + P_Cl * a_Cl_ap)**2 - 4 * (4 * P_Mg * a_Mg_bl + P_Na * a_Na_bl + P_Cl * a_Cl_ap) *
                            (-4 * P_Mg * a_Mg_ap - P_Na * a_Na_ap - P_Cl * a_Cl_bl)) - P_Na * a_Na_bl + P_Na * a_Na_ap + P_Cl * a_Cl_bl - P_Cl * a_Cl_ap) /
                            (2 * (4 * P_Mg * a_Mg_bl + P_Na * a_Na_bl + P_Cl * a_Cl_ap)))
    membrane_pot = u * R * T / F  # in V
    return membrane_pot


def EMF(equilibrium_pot, nernst_pot):
    """Electromotive force driving an ion: the gap between its Nernst potential and the membrane potential.

    Args:
        equilibrium_pot: The membrane potential at the boundary (from a Goldman-family equation).
        nernst_pot: The ion's own Nernst (equilibrium) potential.

    Returns:
        The EMF in volts. E.g. if nernst_pot is +60 mV for Na+ and equilibrium_pot
        is -70 mV, this returns +130 mV: a strong pull on Na+ from apical to
        basolateral.
    """
    return nernst_pot - equilibrium_pot


def calculate_flux(emf, p, z, apical_comp, basolateral_comp, ion_name):
    """Ion flux across a junction, proportional to EMF, permeability, and donor-side concentration.

    The donor compartment is whichever side the net electrochemical drive
    (``emf * p * z``) pushes ions away from: ``apical_comp`` when driving flux
    from apical to basolateral, ``basolateral_comp`` otherwise (including the
    exact zero case).

    Args:
        emf: Electromotive force for this ion (see ``EMF``).
        p: Permeability of this ion at the junction.
        z: Ion valence.
        apical_comp: The apical ``Compartment``.
        basolateral_comp: The basolateral ``Compartment``.
        ion_name: Key into each compartment's ``concentrations`` dict.

    Returns:
        The flux (sign indicates direction: positive = apical to basolateral).
    """
    conc_apical = apical_comp.concentrations[ion_name]
    conc_basolateral = basolateral_comp.concentrations[ion_name]
    if emf * p * z > 0:  # ions move from apical to basolateral
        return emf * p * z * conc_apical
    else:  # ions move from basolateral to apical
        return emf * p * z * conc_basolateral


def ion_valence(ion_name):
    """Valence of an ion key: +1 for 'Na', -1 for 'Cl', and +2 for anything else
    (the model's only other ion is Mg2+)."""
    if ion_name == 'Na':
        return 1
    if ion_name == 'Cl':
        return -1
    return 2


def _ghk_weight(x):
    """``x / (1 - exp(-x))``, which tends to 1 as x -> 0, and its derivative.

    Uses ``expm1`` to stay accurate for small x, and a Taylor series where even
    that loses digits."""
    x = np.asarray(x, dtype=float)
    tiny = np.abs(x) < 1e-12
    small = np.abs(x) < 1e-3
    safe = np.where(tiny, 1.0, x)
    one_minus_exp = -np.expm1(-safe)
    weight = np.where(tiny, 1.0 + x / 2, safe / one_minus_exp)
    derivative = np.where(small, 0.5 + x / 6, (one_minus_exp - safe * np.exp(-safe)) / one_minus_exp**2)
    return weight, derivative


def ghk_flux(p, z, conc_apical, conc_basolateral, membrane_pot, R, T, F):
    """Goldman-Hodgkin-Katz (GHK) flux of one ion across a junction.

    The flux equation the Goldman-family potentials belong to: an ion's GHK flux
    is zero at its own Nernst potential, and at ``goldmann_equation`` /
    ``divalent_membrane_potential`` the GHK fluxes of all ions together carry
    exactly zero net charge. Used when ``Scenario.flux_model == 'ghk'``.

    Scaled by RT/F, so that for a small driving force it reduces to the linear
    law of ``calculate_flux``, with the mean of the two concentrations in place
    of the donor-side one::

        ghk_flux ~= p * z * (conc_apical + conc_basolateral) / 2 * (E_nernst - membrane_pot)

    This keeps time and flow units comparable between the two flux models.

    Works element-wise on numpy arrays as well as on plain numbers.

    Args:
        p: Permeability of this ion at the junction.
        z: Ion valence.
        conc_apical: Apical concentration.
        conc_basolateral: Basolateral concentration.
        membrane_pot: Voltage across the junction (volts), in the sign convention
            of ``Junctions.calculate_potentials`` (its zero-flux value for one
            ion is that ion's ``nernst_equation`` potential).
        R: Gas constant.
        T: Absolute temperature (K).
        F: Faraday constant.

    Returns:
        The flux (sign indicates direction: positive = apical to basolateral).
    """
    x = -z * F * membrane_pot / (R * T)
    weight, _ = _ghk_weight(x)
    return (R * T / F) * p * weight * (conc_apical - conc_basolateral * np.exp(-x))


def ghk_flux_derivative(p, z, conc_apical, conc_basolateral, membrane_pot, R, T, F):
    """d(``ghk_flux``)/d(``membrane_pot``), same arguments as ``ghk_flux``.

    ``-z`` times this, summed over ions, is a junction's slope conductance: how
    much its net charge flux changes per volt. The engine uses it to solve for
    the potentials at which no compartment gains net charge.
    """
    x = -z * F * membrane_pot / (R * T)
    weight, weight_derivative = _ghk_weight(x)
    decay = np.exp(-x)
    # d(flux)/dx times dx/d(membrane_pot) = -zF/(RT); the RT/F prefactor cancels.
    return -z * p * (weight_derivative * (conc_apical - conc_basolateral * decay) + weight * conc_basolateral * decay)


def calculate_ion_change(flux, vol_liters, dt, avogadro=_AVOGADRO):
    """Convert a flux into the number of ions gained/lost over one timestep.

    Args:
        flux: Ion flux, as returned by ``calculate_flux``.
        vol_liters: Compartment volume in liters.
        dt: Timestep duration (s).
        avogadro: Avogadro constant (defaults to ``scipy.constants.Avogadro``).

    Returns:
        The change in ion count for this timestep.
    """
    ion_change = flux * dt * vol_liters * avogadro
    return ion_change


def shared_voltage(U1, U2, R1, R2):
    """Combine two parallel junctions' potentials into one shared (Thevenin-equivalent) voltage.

    Used when two parallel paracellular pathways (e.g. different claudin
    isoforms) with different resistances connect the same two compartments:
    physically, they must share one voltage at that boundary, found here as
    the terminal voltage of the equivalent Thevenin circuit.

    This is the two-branch case of the nodal analysis ``engine.run_simulation``
    uses for the whole compartment network (Millman's theorem,
    ``(U1/R1 + U2/R2) / (1/R1 + 1/R2)``; see ``engine._prepare_network``) with
    ``flux_model='linear'``. The engine no longer calls it directly;
    ``engine.permeability_mixing_curve`` does.

    Args:
        U1: Potential computed independently for pathway 1.
        U2: Potential computed independently for pathway 2.
        R1: Resistance of pathway 1.
        R2: Resistance of pathway 2.

    Returns:
        The shared terminal voltage ``U_k``.
    """
    I_a = (U1 - U2) / (R1 + R2)  # equalization current
    U_k = U1 - I_a * R1  # shared terminal voltage
    return U_k
