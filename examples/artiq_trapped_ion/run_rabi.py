"""Run the Stanza-to-ARTIQ Rabi contract example."""

from pathlib import Path

from stanza.integrations.artiq import ARTIQBackend
from stanza.routines import RoutineRunner
from stanza.routines.builtins.trapped_ion import (
    trapped_ion_rabi_calibration,  # noqa: F401
)

HERE = Path(__file__).resolve().parent

backend = ARTIQBackend.from_yaml(HERE / "artiq.yaml")
runner = RoutineRunner(resources=[backend])
result = runner.run(
    "trapped_ion_rabi_calibration",
    target_ion="ion_0",
    pulse_duration_start_s=0.0,
    pulse_duration_stop_s=50e-6,
    num_points=51,
    shots_per_point=100,
    min_r_squared=0.9,
    min_contrast=0.2,
    publish_calibration=True,
    experiment_options={
        "simulation_pi_time_s": 12.5e-6,
        "simulation_contrast": 0.9,
        "simulation_offset": 0.05,
    },
)

print(
    {
        "rid": result["rid"],
        "accepted": result["accepted"],
        "pi_time_s": result["fit"]["pi_time_s"],
        "r_squared": result["fit"]["r_squared"],
    }
)
