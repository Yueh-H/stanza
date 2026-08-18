from __future__ import annotations

import json
from unittest.mock import Mock

import numpy as np
import pytest

from stanza.integrations.artiq import ARTIQBackend, ARTIQConfig, ARTIQRunResult
from stanza.registry import ResourceRegistry, ResultsRegistry
from stanza.routines import RoutineContext
from stanza.routines.builtins.trapped_ion.contracts import RABI_SCAN_CONFIG_ARGUMENT
from stanza.routines.builtins.trapped_ion.rabi import (
    fit_rabi_oscillation,
    trapped_ion_rabi_calibration,
)


def make_backend() -> ARTIQBackend:
    config = ARTIQConfig.model_validate(
        {
            "experiments": {
                "rabi": {
                    "file": "rabi.py",
                    "class_name": "RabiCalibration",
                    "allowed_targets": ["ion_0"],
                }
            }
        }
    )
    return ARTIQBackend(config, rpc_client_factory=Mock())


def make_context(backend: ARTIQBackend) -> RoutineContext:
    return RoutineContext(ResourceRegistry(backend), ResultsRegistry())


def test_fit_rabi_oscillation_recovers_pi_time_with_phase():
    durations = np.linspace(0.0, 60e-6, 121)
    expected_pi_time = 12.5e-6
    phase = 0.08
    probabilities = (
        0.88 * np.sin(np.pi * durations / (2.0 * expected_pi_time) + phase) ** 2 + 0.06
    )

    fit = fit_rabi_oscillation(durations, probabilities)

    expected_first_max = (np.pi / 2.0 - phase) / (np.pi / (2.0 * expected_pi_time))
    assert fit.pi_time_s == pytest.approx(expected_first_max, rel=2e-3)
    assert fit.amplitude == pytest.approx(0.88, rel=2e-3)
    assert fit.offset == pytest.approx(0.06, abs=2e-3)
    assert fit.r_squared > 0.9999


def test_rabi_routine_submits_contract_fits_and_publishes_calibration():
    backend = make_backend()
    published: dict[str, object] = {}

    def run_experiment(
        alias,
        arguments,
        *,
        result_dataset_prefix,
        result_fields,
        done_suffix,
        rid_suffix,
        timeout_s=None,
    ):
        assert alias == "rabi"
        assert set(result_fields) == {
            "status",
            "pulse_durations_s",
            "excited_counts",
            "shots_per_point",
            "shots_completed",
        }
        assert done_suffix == "done"
        assert rid_suffix == "rid"
        config = json.loads(arguments[RABI_SCAN_CONFIG_ARGUMENT])
        assert config["target_ion"] == "ion_0"
        assert config["result_dataset_prefix"] == result_dataset_prefix
        durations = np.asarray(config["pulse_durations_s"], dtype=float)
        shots = int(config["shots_per_point"])
        probabilities = 0.9 * np.sin(np.pi * durations / (2.0 * 12.5e-6)) ** 2 + 0.05
        counts = np.rint(probabilities * shots).astype(int)
        return ARTIQRunResult(
            rid=73,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "pulse_durations_s": durations,
                "excited_counts": counts,
                "shots_per_point": shots,
                "shots_completed": shots * durations.size,
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]
    backend.set_datasets = Mock(  # type: ignore[method-assign]
        side_effect=lambda values: published.update(values)
    )

    result = trapped_ion_rabi_calibration(
        make_context(backend),
        target_ion="ion_0",
        pulse_duration_start_s=0.0,
        pulse_duration_stop_s=50e-6,
        num_points=81,
        shots_per_point=1000,
        publish_calibration=True,
        min_r_squared=0.95,
        min_contrast=0.5,
    )

    assert result["accepted"] is True
    assert result["rid"] == 73
    assert result["fit"]["pi_time_s"] == pytest.approx(12.5e-6, rel=0.02)
    assert published["calibration.trapped_ion.ion_0.rabi.ready"] is True
    assert published["calibration.trapped_ion.ion_0.rabi.last_rid"] == 73
    assert published["calibration.trapped_ion.ion_0.rabi.pi_time_s"] == pytest.approx(
        12.5e-6, rel=0.02
    )


def test_rabi_routine_rejects_changed_scan_axis():
    backend = make_backend()

    def run_experiment(
        alias,
        arguments,
        *,
        result_dataset_prefix,
        result_fields,
        done_suffix,
        rid_suffix,
        timeout_s=None,
    ):
        config = json.loads(arguments[RABI_SCAN_CONFIG_ARGUMENT])
        durations = np.asarray(config["pulse_durations_s"], dtype=float)
        return ARTIQRunResult(
            rid=74,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "pulse_durations_s": durations + 1e-6,
                "excited_counts": np.zeros(durations.size),
                "shots_per_point": config["shots_per_point"],
                "shots_completed": config["shots_per_point"] * durations.size,
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]

    with pytest.raises(Exception, match="scan axis differs"):
        trapped_ion_rabi_calibration(
            make_context(backend),
            target_ion="ion_0",
            pulse_duration_start_s=0.0,
            pulse_duration_stop_s=50e-6,
            num_points=21,
            shots_per_point=100,
        )


def test_rabi_routine_rejects_invalid_result_prefix_before_submit():
    backend = make_backend()
    backend.run_experiment = Mock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="result_dataset_prefix"):
        trapped_ion_rabi_calibration(
            make_context(backend),
            target_ion="ion_0",
            pulse_duration_start_s=0.0,
            pulse_duration_stop_s=50e-6,
            num_points=21,
            shots_per_point=100,
            result_dataset_prefix="../unsafe",
        )

    backend.run_experiment.assert_not_called()
