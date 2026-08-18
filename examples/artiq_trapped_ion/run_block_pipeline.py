"""Run single-qubit and MS-gate Block pipelines through an ARTIQ master."""

import math
from pathlib import Path

from stanza.integrations.artiq import ARTIQBackend
from stanza.routines import RoutineRunner
from stanza.routines.builtins.trapped_ion import (
    trapped_ion_block_pipeline,  # noqa: F401
)

HERE = Path(__file__).resolve().parent


def summarize(result):
    """Return the process shape without printing every expanded scan point."""
    return {
        "rid": result["rid"],
        "process": result["process"],
        "blocks": [block["id"] for block in result["execution_plan"]["blocks"]],
        "num_points": len(result["scan_points"]),
        "probability_range": (
            min(result["signal_probability"]),
            max(result["signal_probability"]),
        ),
    }


backend = ARTIQBackend.from_yaml(HERE / "artiq.yaml")
runner = RoutineRunner(resources=[backend])

# Every combination of amplitude, frequency, duration, and phase is expanded.
single_qubit = runner.run(
    "trapped_ion_block_pipeline",
    target_ion="ion_0",
    process="single_qubit_scan",
    scan_mode="cartesian",
    scan_axes={
        "single_qubit_gate.amplitude": [0.25, 0.75],
        "single_qubit_gate.frequency_hz": [99.95e6, 100e6, 100.05e6],
        "single_qubit_gate.duration_s": [2e-6, 6e-6, 10e-6],
        "single_qubit_gate.phase_rad": [0.0, math.pi / 2],
    },
    fixed_parameters={"sideband_cooling.cycles": 20},
    shots_per_point=100,
)

# Correlated red/blue tones and gate controls advance together as three points.
ms_gate = runner.run(
    "trapped_ion_block_pipeline",
    target_ion="ion_0",
    process="ms_gate_scan",
    scan_mode="zip",
    scan_axes={
        "ms_gate.red_amplitude": [0.3, 0.4, 0.5],
        "ms_gate.blue_amplitude": [0.5, 0.4, 0.3],
        "ms_gate.detuning_hz": [-10e3, 0.0, 10e3],
        "ms_gate.duration_s": [40e-6, 50e-6, 60e-6],
        "ms_gate.spin_phase_rad": [0.0, 0.5, 1.0],
    },
    fixed_parameters={"sideband_cooling.cycles": 20},
    shots_per_point=100,
)

print(summarize(single_qubit))
print(summarize(ms_gate))
