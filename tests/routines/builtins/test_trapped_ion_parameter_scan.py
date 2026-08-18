from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from stanza.integrations.artiq import (
    ARTIQBackend,
    ARTIQConfig,
    ARTIQResultError,
    ARTIQRunResult,
)
from stanza.registry import ResourceRegistry, ResultsRegistry
from stanza.routines import RoutineContext
from stanza.routines.builtins.trapped_ion.contracts import (
    PARAMETER_SCAN_CONFIG_ARGUMENT,
)
from stanza.routines.builtins.trapped_ion.parameter_scan import (
    MAX_PARAMETER_SCAN_POINTS,
    build_parameter_scan,
    trapped_ion_parameter_scan,
)


def make_backend() -> ARTIQBackend:
    config = ARTIQConfig.model_validate(
        {
            "experiments": {
                "parameter_scan": {
                    "file": "parameter_scan.py",
                    "class_name": "ParameterScan",
                    "allowed_targets": ["ion_0"],
                    "allowed_processes": ["demo_pulse_response"],
                }
            }
        }
    )
    return ARTIQBackend(config, rpc_client_factory=Mock())


def make_context(backend: ARTIQBackend) -> RoutineContext:
    return RoutineContext(ResourceRegistry(backend), ResultsRegistry())


def test_build_parameter_scan_cartesian_product_has_canonical_points():
    plan = build_parameter_scan(
        scan_axes={
            "amplitude": [0.25, 0.75],
            "duration_s": [1e-6, 2e-6],
        },
        fixed_parameters={"frequency_hz": 100e6, "phase_rad": 0.5},
    )

    assert plan.scan_mode == "cartesian"
    assert plan.num_points == 4
    assert plan.scan_points == [
        {
            "amplitude": 0.25,
            "frequency_hz": 100e6,
            "duration_s": 1e-6,
            "phase_rad": 0.5,
        },
        {
            "amplitude": 0.25,
            "frequency_hz": 100e6,
            "duration_s": 2e-6,
            "phase_rad": 0.5,
        },
        {
            "amplitude": 0.75,
            "frequency_hz": 100e6,
            "duration_s": 1e-6,
            "phase_rad": 0.5,
        },
        {
            "amplitude": 0.75,
            "frequency_hz": 100e6,
            "duration_s": 2e-6,
            "phase_rad": 0.5,
        },
    ]


def test_build_parameter_scan_zip_walks_axes_in_lockstep():
    plan = build_parameter_scan(
        scan_axes={
            "amplitude": [0.2, 0.8],
            "frequency_hz": [99.9e6, 100.1e6],
            "phase_rad": [0.0, 1.0],
        },
        fixed_parameters={"duration_s": 5e-6},
        scan_mode="zip",
    )

    assert plan.num_points == 2
    assert plan.scan_points[0] == {
        "amplitude": 0.2,
        "frequency_hz": 99.9e6,
        "duration_s": 5e-6,
        "phase_rad": 0.0,
    }
    assert plan.scan_points[1]["amplitude"] == 0.8
    assert plan.scan_points[1]["frequency_hz"] == 100.1e6
    assert plan.scan_points[1]["phase_rad"] == 1.0


@pytest.mark.parametrize(
    ("scan_axes", "fixed_parameters", "scan_mode", "message"),
    [
        (
            {"amplitude": [0.5]},
            {"frequency_hz": 100e6, "duration_s": 1e-6},
            "cartesian",
            "missing: phase_rad",
        ),
        (
            {"amplitude": [1.1]},
            {"frequency_hz": 100e6, "duration_s": 1e-6, "phase_rad": 0.0},
            "cartesian",
            "amplitude must be normalized",
        ),
        (
            {"amplitude": [0.2, 0.4], "phase_rad": [0.0]},
            {"frequency_hz": 100e6, "duration_s": 1e-6},
            "zip",
            "equal lengths",
        ),
    ],
)
def test_build_parameter_scan_rejects_invalid_definitions(
    scan_axes, fixed_parameters, scan_mode, message
):
    with pytest.raises(ValueError, match=message):
        build_parameter_scan(
            scan_axes,
            fixed_parameters,
            scan_mode=scan_mode,
        )


def test_build_parameter_scan_enforces_total_point_limit():
    axis_size = int(MAX_PARAMETER_SCAN_POINTS**0.5) + 1

    with pytest.raises(ValueError, match="maximum"):
        build_parameter_scan(
            scan_axes={
                "amplitude": [index / axis_size for index in range(axis_size)],
                "frequency_hz": [100e6 + index for index in range(axis_size)],
            },
            fixed_parameters={"duration_s": 1e-6, "phase_rad": 0.0},
        )


def test_parameter_scan_submits_and_validates_full_contract():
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
        assert alias == "parameter_scan"
        assert done_suffix == "done"
        assert rid_suffix == "rid"
        assert set(result_fields) == {
            "status",
            "process",
            "target_ion",
            "scan_points_json",
            "signal_counts",
            "shots_per_point",
            "shots_completed",
        }
        config = json.loads(arguments[PARAMETER_SCAN_CONFIG_ARGUMENT])
        assert config["process"] == "demo_pulse_response"
        assert config["target_ion"] == "ion_0"
        assert config["result_dataset_prefix"] == result_dataset_prefix
        points = config["scan_points"]
        shots = config["shots_per_point"]
        return ARTIQRunResult(
            rid=81,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "process": config["process"],
                "target_ion": config["target_ion"],
                "scan_points_json": json.dumps(points),
                "signal_counts": [10 + index for index in range(len(points))],
                "shots_per_point": shots,
                "shots_completed": shots * len(points),
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]

    result = trapped_ion_parameter_scan(
        make_context(backend),
        target_ion="ion_0",
        process="demo_pulse_response",
        scan_axes={
            "amplitude": [0.25, 0.75],
            "duration_s": [1e-6, 2e-6],
        },
        fixed_parameters={"frequency_hz": 100e6, "phase_rad": 0.0},
        shots_per_point=100,
    )

    assert result["rid"] == 81
    assert result["process"] == "demo_pulse_response"
    assert len(result["scan_points"]) == 4
    assert result["signal_counts"] == [10, 11, 12, 13]
    assert result["signal_probability"] == pytest.approx([0.1, 0.11, 0.12, 0.13])


def test_parameter_scan_rejects_non_allowlisted_process_before_submit():
    backend = make_backend()
    backend.run_experiment = Mock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="not allowed"):
        trapped_ion_parameter_scan(
            make_context(backend),
            target_ion="ion_0",
            process="arbitrary_python",
            scan_axes={"amplitude": [0.5]},
            fixed_parameters={
                "frequency_hz": 100e6,
                "duration_s": 1e-6,
                "phase_rad": 0.0,
            },
            shots_per_point=100,
        )

    backend.run_experiment.assert_not_called()


def test_parameter_scan_rejects_changed_returned_point():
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
        config = json.loads(arguments[PARAMETER_SCAN_CONFIG_ARGUMENT])
        points = config["scan_points"]
        points[0]["frequency_hz"] += 1e6
        return ARTIQRunResult(
            rid=82,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "process": config["process"],
                "target_ion": config["target_ion"],
                "scan_points_json": json.dumps(points),
                "signal_counts": [10],
                "shots_per_point": config["shots_per_point"],
                "shots_completed": config["shots_per_point"],
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]

    with pytest.raises(ARTIQResultError, match="changed parameter 'frequency_hz'"):
        trapped_ion_parameter_scan(
            make_context(backend),
            target_ion="ion_0",
            process="demo_pulse_response",
            scan_axes={"amplitude": [0.5]},
            fixed_parameters={
                "frequency_hz": 100e6,
                "duration_s": 1e-6,
                "phase_rad": 0.0,
            },
            shots_per_point=100,
        )
