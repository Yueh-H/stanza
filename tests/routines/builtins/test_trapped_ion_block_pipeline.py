from __future__ import annotations

import json
from pathlib import Path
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
from stanza.routines.builtins.trapped_ion.block_pipeline import (
    MAX_BLOCK_SCAN_POINTS,
    build_block_scan,
    trapped_ion_block_pipeline,
)
from stanza.routines.builtins.trapped_ion.contracts import (
    BLOCK_PIPELINE_CONFIG_ARGUMENT,
)


def make_backend() -> ARTIQBackend:
    config = ARTIQConfig.model_validate(
        {
            "experiments": {
                "block_pipeline": {
                    "file": "block_pipeline.py",
                    "class_name": "BlockPipeline",
                    "allowed_targets": ["ion_0"],
                    "allowed_processes": ["single_qubit_scan", "ms_gate_scan"],
                }
            }
        }
    )
    return ARTIQBackend(config, rpc_client_factory=Mock())


def make_context(backend: ARTIQBackend) -> RoutineContext:
    return RoutineContext(ResourceRegistry(backend), ResultsRegistry())


def test_build_block_scan_expands_namespaced_cartesian_axes():
    plan = build_block_scan(
        scan_axes={
            "single_qubit_gate.amplitude": [0.25, 0.75],
            "single_qubit_gate.duration_s": [2e-6, 6e-6],
        },
        fixed_parameters={"sideband_cooling.cycles": 20},
    )

    assert plan.scan_mode == "cartesian"
    assert plan.num_points == 4
    assert plan.scan_points[0] == {
        "sideband_cooling.cycles": 20.0,
        "single_qubit_gate.amplitude": 0.25,
        "single_qubit_gate.duration_s": 2e-6,
    }
    assert plan.scan_points[-1]["single_qubit_gate.amplitude"] == 0.75
    assert plan.scan_points[-1]["single_qubit_gate.duration_s"] == 6e-6


def test_build_block_scan_zip_supports_correlated_ms_gate_points():
    plan = build_block_scan(
        scan_axes={
            "ms_gate.red_amplitude": [0.3, 0.4, 0.5],
            "ms_gate.blue_amplitude": [0.5, 0.4, 0.3],
            "ms_gate.detuning_hz": [-10e3, 0.0, 10e3],
            "ms_gate.spin_phase_rad": [0.0, 0.5, 1.0],
        },
        scan_mode="zip",
    )

    assert plan.num_points == 3
    assert plan.scan_points[1] == {
        "ms_gate.blue_amplitude": 0.4,
        "ms_gate.detuning_hz": 0.0,
        "ms_gate.red_amplitude": 0.4,
        "ms_gate.spin_phase_rad": 0.5,
    }


@pytest.mark.parametrize(
    ("scan_axes", "fixed_parameters", "scan_mode", "message"),
    [
        ({"amplitude": [0.5]}, {}, "cartesian", "block_id.parameter"),
        (
            {"gate.amplitude": [0.5]},
            {"gate.amplitude": 0.4},
            "cartesian",
            "both scanned and fixed",
        ),
        (
            {"gate.amplitude": [0.2, 0.4], "gate.phase_rad": [0.0]},
            {},
            "zip",
            "equal lengths",
        ),
        ({"gate.amplitude": [True]}, {}, "cartesian", "must be numeric"),
    ],
)
def test_build_block_scan_rejects_invalid_definitions(
    scan_axes, fixed_parameters, scan_mode, message
):
    with pytest.raises(ValueError, match=message):
        build_block_scan(
            scan_axes,
            fixed_parameters,
            scan_mode=scan_mode,
        )


def test_build_block_scan_enforces_point_limit():
    axis_size = int(MAX_BLOCK_SCAN_POINTS**0.5) + 1

    with pytest.raises(ValueError, match="1 to"):
        build_block_scan(
            scan_axes={
                "gate.amplitude": range(axis_size),
                "gate.phase_rad": range(axis_size),
            }
        )


def test_block_pipeline_submits_process_and_returns_device_bindings():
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
        assert alias == "block_pipeline"
        assert done_suffix == "done"
        assert rid_suffix == "rid"
        assert set(result_fields) == {
            "status",
            "process",
            "target_ion",
            "execution_plan_json",
            "scan_points_json",
            "signal_counts",
            "shots_per_point",
            "shots_completed",
        }
        request = json.loads(arguments[BLOCK_PIPELINE_CONFIG_ARGUMENT])
        points = request["scan_points"]
        shots = request["shots_per_point"]
        execution_plan = {
            "process": request["process"],
            "target_ion": request["target_ion"],
            "blocks": [
                {
                    "id": "precooling",
                    "type": "precooling",
                    "cadence": "per_shot",
                    "bindings": {
                        "cooling_dds": ["urukul0_ch0"],
                        "repump_dds": ["urukul0_ch1"],
                    },
                },
                {
                    "id": "ms_gate",
                    "type": "ms_gate",
                    "cadence": "per_shot",
                    "bindings": {
                        "red_tone_dds": ["urukul1_ch0", "urukul1_ch1"],
                        "blue_tone_dds": ["urukul1_ch2", "urukul1_ch3"],
                    },
                },
                {
                    "id": "detection",
                    "type": "detection",
                    "cadence": "per_shot",
                    "bindings": {"photon_counter": ["pmt"]},
                },
            ],
        }
        return ARTIQRunResult(
            rid=91,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "process": request["process"],
                "target_ion": request["target_ion"],
                "execution_plan_json": json.dumps(execution_plan),
                "scan_points_json": json.dumps(points),
                "signal_counts": [25 + index for index in range(len(points))],
                "shots_per_point": shots,
                "shots_completed": shots * len(points),
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]

    result = trapped_ion_block_pipeline(
        make_context(backend),
        target_ion="ion_0",
        process="ms_gate_scan",
        scan_axes={
            "ms_gate.red_amplitude": [0.3, 0.5],
            "ms_gate.blue_amplitude": [0.3, 0.5],
        },
        fixed_parameters={"sideband_cooling.cycles": 20},
        shots_per_point=100,
    )

    assert result["rid"] == 91
    assert len(result["scan_points"]) == 4
    ms_gate = result["execution_plan"]["blocks"][1]
    assert ms_gate["bindings"]["red_tone_dds"] == [
        "urukul1_ch0",
        "urukul1_ch1",
    ]
    assert result["signal_probability"] == pytest.approx([0.25, 0.26, 0.27, 0.28])


def test_block_pipeline_rejects_non_allowlisted_process_before_submit():
    backend = make_backend()
    backend.run_experiment = Mock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="not allowed"):
        trapped_ion_block_pipeline(
            make_context(backend),
            target_ion="ion_0",
            process="uploaded_python",
            scan_axes={"single_qubit_gate.amplitude": [0.5]},
            shots_per_point=100,
        )

    backend.run_experiment.assert_not_called()


def test_block_pipeline_rejects_changed_scan_point():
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
        request = json.loads(arguments[BLOCK_PIPELINE_CONFIG_ARGUMENT])
        points = request["scan_points"]
        points[0]["single_qubit_gate.amplitude"] = 0.9
        execution_plan = {
            "process": request["process"],
            "target_ion": request["target_ion"],
            "blocks": [
                {
                    "id": "single_qubit_gate",
                    "type": "single_qubit_gate",
                    "cadence": "per_shot",
                    "bindings": {"carrier_dds": ["urukul0_ch0"]},
                }
            ],
        }
        return ARTIQRunResult(
            rid=92,
            result_dataset_prefix=result_dataset_prefix,
            values={
                "status": "success",
                "process": request["process"],
                "target_ion": request["target_ion"],
                "execution_plan_json": json.dumps(execution_plan),
                "scan_points_json": json.dumps(points),
                "signal_counts": [10],
                "shots_per_point": request["shots_per_point"],
                "shots_completed": request["shots_per_point"],
            },
        )

    backend.run_experiment = Mock(side_effect=run_experiment)  # type: ignore[method-assign]

    with pytest.raises(
        ARTIQResultError, match="changed parameter 'single_qubit_gate.amplitude'"
    ):
        trapped_ion_block_pipeline(
            make_context(backend),
            target_ion="ion_0",
            process="single_qubit_scan",
            scan_axes={"single_qubit_gate.amplitude": [0.5]},
            shots_per_point=100,
        )


def test_reference_manifest_defines_requested_pipelines_and_multi_dds_binding():
    repo_root = Path(__file__).resolve().parents[3]
    path = (
        repo_root
        / "examples"
        / "artiq_trapped_ion"
        / "artiq_repository"
        / "block_pipeline.json"
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["processes"]["single_qubit_scan"] == [
        "precooling",
        "doppler_cooling",
        "sideband_cooling",
        "state_init",
        "single_qubit_gate",
        "detection",
    ]
    assert manifest["processes"]["ms_gate_scan"][-2:] == ["ms_gate", "detection"]
    assert len(manifest["blocks"]["single_qubit_gate"]["bindings"]["carrier_dds"]) == 1
    assert len(manifest["blocks"]["ms_gate"]["bindings"]["red_tone_dds"]) == 2
    assert len(manifest["blocks"]["ms_gate"]["bindings"]["blue_tone_dds"]) == 2
