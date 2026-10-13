"""Regenerate tests/data/tal_regression_baseline.npz from the current package.

Run this and commit the resulting .npz whenever you INTENTIONALLY change a
hardcoded scientific value in paracellular_transport/config.py (a permeability,
resistance, concentration, etc.) -- the regression test in test_engine.py
compares against this file, so it needs refreshing to reflect the new,
deliberately-changed numbers. Do not run this to "fix" a failing regression
test without first confirming the change in output was intentional.

The committed baseline was recorded by the pre-refactor fixed-step Euler loop
(20 steps of 1e-4). Regenerating it now records the BDF solution at the same 20
times instead. Flows are stored as ions per Euler step (flow rate x BASELINE_DT),
the format test_engine.py expects.

Usage:
    python tests/regenerate_baseline.py
"""
from pathlib import Path

import numpy as np

from paracellular_transport.config import TAL_STATE1, TAL_STATE2_AVG, TAL_STATE2_PARALLEL
from paracellular_transport.engine import run_scenario, with_simulation_time

N_POINTS = 20  # keep in sync with tests/test_engine.py's short_run(..., 20) calls
BASELINE_DT = 1e-4  # keep in sync with tests/test_engine.py's BASELINE_DT
OUTPUT_PATH = Path(__file__).parent / "data" / "tal_regression_baseline.npz"


def baseline_run(scenario):
    return run_scenario(with_simulation_time(scenario, t_end=(N_POINTS - 1) * BASELINE_DT, n_output_points=N_POINTS))


def flatten(prefix, out, result, flow_key_by_pathway):
    out[f"{prefix}_time_axis"] = np.array(result.time_axis)
    for comp, ions in result.concentration_history.items():
        for ion, vals in ions.items():
            out[f"{prefix}_history_{comp}_{ion}"] = np.array(vals)
    for pathway_name, junctions in result.flow_history.items():
        base_key = flow_key_by_pathway[pathway_name]
        for junction, ions in junctions.items():
            jkey = junction.replace("->", "_to_")
            for ion, vals in ions.items():
                out[f"{prefix}_{base_key}_{jkey}_{ion}"] = np.array(vals) * BASELINE_DT
    for pathway_name, junctions in result.potential_history.items():
        base_key = flow_key_by_pathway[pathway_name].replace("flow", "pot")
        for junction, vals in junctions.items():
            jkey = junction.replace("->", "_to_")
            out[f"{prefix}_{base_key}_{jkey}"] = np.array(vals)


def main():
    out = {}
    flatten("state1", out, baseline_run(TAL_STATE1), {'10b': 'flow10b'})
    flatten("state2_parallel", out, baseline_run(TAL_STATE2_PARALLEL), {'10b': 'flow10b', '16_19': 'flow1619'})
    flatten("state2_avg", out, baseline_run(TAL_STATE2_AVG), {'avg': 'flow10b'})

    np.savez(OUTPUT_PATH, **out)
    print(f"Saved {len(out)} arrays to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
