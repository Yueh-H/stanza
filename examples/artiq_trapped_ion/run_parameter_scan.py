"""Run a four-axis Stanza-to-ARTIQ parameter scan."""

from pathlib import Path

from stanza.integrations.artiq import ARTIQBackend
from stanza.routines import RoutineRunner
from stanza.routines.builtins.trapped_ion import (
    trapped_ion_parameter_scan,  # noqa: F401
)

HERE = Path(__file__).resolve().parent

backend = ARTIQBackend.from_yaml(HERE / "artiq.yaml")
runner = RoutineRunner(resources=[backend])
result = runner.run(
    "trapped_ion_parameter_scan",
    target_ion="ion_0",
    process="demo_pulse_response",
    scan_mode="cartesian",
    scan_axes={
        "amplitude": [0.25, 0.75],
        "frequency_hz": [99.95e6, 100e6, 100.05e6],
        "duration_s": [2e-6, 6e-6, 10e-6],
        "phase_rad": [0.0, 1.5707963267948966],
    },
    fixed_parameters={},
    shots_per_point=100,
    experiment_options={
        "simulation_resonance_frequency_hz": 100e6,
        "simulation_full_scale_rabi_rate_hz": 80e3,
        "simulation_contrast": 0.9,
        "simulation_offset": 0.05,
    },
)

print(
    {
        "rid": result["rid"],
        "process": result["process"],
        "num_points": len(result["scan_points"]),
        "probability_range": (
            min(result["signal_probability"]),
            max(result["signal_probability"]),
        ),
    }
)
