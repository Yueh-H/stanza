"""Composable trapped-ion Block pipelines executed by an ARTIQ master."""

from __future__ import annotations

import itertools
import json
import math
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from stanza.integrations.artiq import ARTIQBackend, ARTIQResultError
from stanza.logger.session import LoggerSession
from stanza.routines.builtins.trapped_ion.contracts import (
    BLOCK_PIPELINE_CONFIG_ARGUMENT,
    BLOCK_PIPELINE_EXPERIMENT_ALIAS,
    BLOCK_PIPELINE_ROUTINE_NAME,
    BLOCK_PIPELINE_SCHEMA_VERSION,
    RESULT_DONE_SUFFIX,
    RESULT_EXECUTION_PLAN_JSON_SUFFIX,
    RESULT_PROCESS_SUFFIX,
    RESULT_RID_SUFFIX,
    RESULT_SCAN_POINTS_JSON_SUFFIX,
    RESULT_SHOTS_COMPLETED_SUFFIX,
    RESULT_SHOTS_PER_POINT_SUFFIX,
    RESULT_SIGNAL_COUNTS_SUFFIX,
    RESULT_STATUS_SUFFIX,
    RESULT_TARGET_ION_SUFFIX,
    SCAN_MODE_CARTESIAN,
    SCAN_MODE_ZIP,
)
from stanza.routines.core import RoutineContext, routine

MAX_BLOCK_SCAN_POINTS = 10_000

_BLOCK_PARAMETER_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEVICE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_DATASET_COMPONENT = re.compile(r"[^A-Za-z0-9_-]+")
_DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_SCAN_MODES = {SCAN_MODE_CARTESIAN, SCAN_MODE_ZIP}
_CADENCES = {"per_run", "per_point", "per_shot"}


@dataclass(frozen=True)
class BlockScanPlan:
    """Validated namespaced Block scan and its expanded points."""

    scan_mode: str
    scan_axes: dict[str, list[float]]
    fixed_parameters: dict[str, float]
    scan_points: list[dict[str, float]]

    @property
    def num_points(self) -> int:
        return len(self.scan_points)


def build_block_scan(
    scan_axes: Mapping[str, Any],
    fixed_parameters: Mapping[str, Any] | None = None,
    *,
    scan_mode: str = SCAN_MODE_CARTESIAN,
) -> BlockScanPlan:
    """Expand ``block_id.parameter`` axes as Cartesian or lock-step points."""
    if not isinstance(scan_mode, str):
        raise ValueError("scan_mode must be a string")
    mode = scan_mode.strip().lower()
    if mode not in _SCAN_MODES:
        raise ValueError("scan_mode must be 'cartesian' or 'zip'")
    if not isinstance(scan_axes, Mapping) or not scan_axes:
        raise ValueError("scan_axes must be a non-empty mapping")
    if fixed_parameters is None:
        fixed_parameters = {}
    if not isinstance(fixed_parameters, Mapping):
        raise ValueError("fixed_parameters must be a mapping")

    axis_paths = set(scan_axes)
    fixed_paths = set(fixed_parameters)
    for path in axis_paths | fixed_paths:
        _validate_parameter_path(path)
    overlap = sorted(axis_paths & fixed_paths)
    if overlap:
        raise ValueError(
            "Parameters cannot be both scanned and fixed: " + ", ".join(overlap)
        )

    normalized_axes = {
        path: _normalize_axis(path, scan_axes[path]) for path in sorted(axis_paths)
    }
    normalized_fixed = {
        path: _numeric_value(path, fixed_parameters[path])
        for path in sorted(fixed_paths)
    }
    axis_order = list(normalized_axes)
    coordinates: Iterable[tuple[float, ...]]

    if mode == SCAN_MODE_CARTESIAN:
        point_count = math.prod(len(normalized_axes[path]) for path in axis_order)
        _validate_point_count(point_count)
        coordinates = itertools.product(*(normalized_axes[path] for path in axis_order))
    else:
        lengths = {len(values) for values in normalized_axes.values()}
        if len(lengths) != 1:
            raise ValueError("zip scan axes must have equal lengths")
        point_count = lengths.pop()
        _validate_point_count(point_count)
        coordinates = zip(*(normalized_axes[path] for path in axis_order), strict=True)

    points: list[dict[str, float]] = []
    for coordinate in coordinates:
        values = {**normalized_fixed, **dict(zip(axis_order, coordinate, strict=True))}
        points.append({path: values[path] for path in sorted(values)})

    return BlockScanPlan(
        scan_mode=mode,
        scan_axes=normalized_axes,
        fixed_parameters=normalized_fixed,
        scan_points=points,
    )


@routine(name=BLOCK_PIPELINE_ROUTINE_NAME)
def trapped_ion_block_pipeline(
    ctx: RoutineContext,
    target_ion: str,
    process: str,
    scan_axes: dict[str, Any],
    shots_per_point: int,
    fixed_parameters: dict[str, Any] | None = None,
    scan_mode: str = SCAN_MODE_CARTESIAN,
    experiment_alias: str = BLOCK_PIPELINE_EXPERIMENT_ALIAS,
    result_dataset_prefix: str = "stanza.trapped_ion.block_pipeline",
    experiment_options: dict[str, Any] | None = None,
    session: LoggerSession | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an allowlisted preparation/gate/detection Block process."""
    backend = getattr(ctx.resources, "artiq", None)
    if not isinstance(backend, ARTIQBackend):
        raise TypeError(
            "trapped_ion_block_pipeline requires an ARTIQBackend resource named 'artiq'"
        )
    target = _non_empty_string(target_ion, "target_ion")
    process_name = _non_empty_string(process, "process")
    shots = _positive_integer(shots_per_point, "shots_per_point")

    backend.validate_target(experiment_alias, target)
    backend.validate_process(experiment_alias, process_name)
    plan = build_block_scan(
        scan_axes,
        fixed_parameters,
        scan_mode=scan_mode,
    )
    run_prefix = _new_result_prefix(result_dataset_prefix, target, process_name)
    request = {
        "schema_version": BLOCK_PIPELINE_SCHEMA_VERSION,
        "routine": BLOCK_PIPELINE_ROUTINE_NAME,
        "process": process_name,
        "target_ion": target,
        "scan_mode": plan.scan_mode,
        "scan_axes": plan.scan_axes,
        "fixed_parameters": plan.fixed_parameters,
        "scan_points": plan.scan_points,
        "shots_per_point": shots,
        "result_dataset_prefix": run_prefix,
        "experiment_options": dict(experiment_options or {}),
    }
    try:
        request_json = _canonical_json(request)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Block pipeline request is not JSON serializable: {exc}"
        ) from exc

    run = backend.run_experiment(
        experiment_alias,
        {BLOCK_PIPELINE_CONFIG_ARGUMENT: request_json},
        result_dataset_prefix=run_prefix,
        done_suffix=RESULT_DONE_SUFFIX,
        rid_suffix=RESULT_RID_SUFFIX,
        result_fields={
            "status": RESULT_STATUS_SUFFIX,
            "process": RESULT_PROCESS_SUFFIX,
            "target_ion": RESULT_TARGET_ION_SUFFIX,
            "execution_plan_json": RESULT_EXECUTION_PLAN_JSON_SUFFIX,
            "scan_points_json": RESULT_SCAN_POINTS_JSON_SUFFIX,
            "signal_counts": RESULT_SIGNAL_COUNTS_SUFFIX,
            "shots_per_point": RESULT_SHOTS_PER_POINT_SUFFIX,
            "shots_completed": RESULT_SHOTS_COMPLETED_SUFFIX,
        },
    )
    values = run.values
    if values["status"] != "success":
        raise ARTIQResultError(
            f"ARTIQ Block pipeline returned status={values['status']!r}"
        )
    if values["process"] != process_name:
        raise ARTIQResultError("ARTIQ Block pipeline changed the process identity")
    if values["target_ion"] != target:
        raise ARTIQResultError("ARTIQ Block pipeline changed the target identity")

    returned_points = _parse_points(values["scan_points_json"])
    _validate_returned_points(plan.scan_points, returned_points)
    execution_plan = _parse_execution_plan(
        values["execution_plan_json"], process_name, target
    )
    signal_counts = np.asarray(values["signal_counts"], dtype=float)
    returned_shots = _result_integer(values["shots_per_point"], "shots_per_point")
    shots_completed = _result_integer(values["shots_completed"], "shots_completed")
    _validate_measurements(
        point_count=plan.num_points,
        signal_counts=signal_counts,
        requested_shots=shots,
        returned_shots=returned_shots,
        shots_completed=shots_completed,
    )
    probability = signal_counts / returned_shots

    if session is not None:
        session.log_sweep(
            "trapped_ion_block_pipeline",
            np.arange(plan.num_points),
            probability,
            "scan point index",
            "detection probability",
            metadata={
                "rid": run.rid,
                "target_ion": target,
                "process": process_name,
                "execution_plan": execution_plan,
                "scan_mode": plan.scan_mode,
            },
        )

    return {
        "rid": run.rid,
        "target_ion": target,
        "process": process_name,
        "result_dataset_prefix": run.result_dataset_prefix,
        "execution_plan": execution_plan,
        "scan_mode": plan.scan_mode,
        "scan_axes": plan.scan_axes,
        "fixed_parameters": plan.fixed_parameters,
        "scan_points": returned_points,
        "signal_counts": signal_counts.astype(int).tolist(),
        "signal_probability": probability.tolist(),
        "shots_per_point": returned_shots,
        "shots_completed": shots_completed,
    }


def _parse_execution_plan(value: Any, process: str, target: str) -> dict[str, Any]:
    raw = _load_json_object(value, "execution_plan_json")
    if raw.get("process") != process or raw.get("target_ion") != target:
        raise ARTIQResultError("ARTIQ execution plan identity mismatch")
    raw_blocks = raw.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise ARTIQResultError("ARTIQ execution plan must contain Blocks")

    blocks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, block in enumerate(raw_blocks):
        if not isinstance(block, dict):
            raise ARTIQResultError(f"ARTIQ execution Block {index} must be a mapping")
        block_id = block.get("id")
        block_type = block.get("type")
        cadence = block.get("cadence")
        bindings = block.get("bindings")
        if not isinstance(block_id, str) or not _IDENTIFIER.fullmatch(block_id):
            raise ARTIQResultError(f"ARTIQ execution Block {index} has invalid id")
        if block_id in seen:
            raise ARTIQResultError(f"ARTIQ execution Block is duplicated: {block_id}")
        seen.add(block_id)
        if not isinstance(block_type, str) or not _IDENTIFIER.fullmatch(block_type):
            raise ARTIQResultError(f"ARTIQ execution Block {block_id} has invalid type")
        if cadence not in _CADENCES:
            raise ARTIQResultError(
                f"ARTIQ execution Block {block_id} has invalid cadence"
            )
        normalized_bindings = _parse_bindings(bindings, block_id)
        blocks.append(
            {
                "id": block_id,
                "type": block_type,
                "cadence": cadence,
                "bindings": normalized_bindings,
            }
        )
    return {"process": process, "target_ion": target, "blocks": blocks}


def _parse_bindings(value: Any, block_id: str) -> dict[str, list[str]]:
    if not isinstance(value, dict) or not value:
        raise ARTIQResultError(f"ARTIQ execution Block {block_id} has no bindings")
    bindings: dict[str, list[str]] = {}
    for role, devices in value.items():
        if not isinstance(role, str) or not _IDENTIFIER.fullmatch(role):
            raise ARTIQResultError(f"ARTIQ execution Block {block_id} has invalid role")
        if not isinstance(devices, list) or not devices:
            raise ARTIQResultError(
                f"ARTIQ execution Block {block_id}.{role} has no devices"
            )
        if any(
            not isinstance(device, str) or not _DEVICE_NAME.fullmatch(device)
            for device in devices
        ):
            raise ARTIQResultError(
                f"ARTIQ execution Block {block_id}.{role} has invalid devices"
            )
        bindings[role] = devices
    return bindings


def _parse_points(value: Any) -> list[dict[str, float]]:
    if not isinstance(value, str):
        raise ARTIQResultError("ARTIQ scan_points_json must be a string")
    try:
        raw_points = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ARTIQResultError("ARTIQ scan_points_json is invalid JSON") from exc
    if not isinstance(raw_points, list) or len(raw_points) > MAX_BLOCK_SCAN_POINTS:
        raise ARTIQResultError("ARTIQ scan_points_json has an invalid point list")

    points: list[dict[str, float]] = []
    for index, raw_point in enumerate(raw_points):
        if not isinstance(raw_point, dict):
            raise ARTIQResultError(f"ARTIQ Block scan point {index} must be a mapping")
        try:
            point = {
                _validate_parameter_path(path): _numeric_value(path, raw_value)
                for path, raw_value in raw_point.items()
            }
        except ValueError as exc:
            raise ARTIQResultError(
                f"Invalid ARTIQ Block scan point {index}: {exc}"
            ) from exc
        points.append({path: point[path] for path in sorted(point)})
    return points


def _validate_returned_points(
    requested: list[dict[str, float]], returned: list[dict[str, float]]
) -> None:
    if len(requested) != len(returned):
        raise ARTIQResultError("ARTIQ returned the wrong number of Block scan points")
    for index, (expected, actual) in enumerate(zip(requested, returned, strict=True)):
        if set(expected) != set(actual):
            raise ARTIQResultError(f"ARTIQ Block scan point {index} changed parameters")
        for path in expected:
            if not np.isclose(expected[path], actual[path], rtol=1e-12, atol=1e-15):
                raise ARTIQResultError(
                    f"ARTIQ Block scan point {index} changed parameter '{path}'"
                )


def _validate_measurements(
    *,
    point_count: int,
    signal_counts: np.ndarray,
    requested_shots: int,
    returned_shots: int,
    shots_completed: int,
) -> None:
    if signal_counts.ndim != 1 or signal_counts.size != point_count:
        raise ARTIQResultError("ARTIQ signal_counts has the wrong shape")
    if returned_shots != requested_shots:
        raise ARTIQResultError("ARTIQ Block pipeline changed shots_per_point")
    if shots_completed != requested_shots * point_count:
        raise ARTIQResultError("ARTIQ Block pipeline returned incomplete shots")
    if not np.all(np.isfinite(signal_counts)):
        raise ARTIQResultError("ARTIQ signal counts must be finite")
    if np.any(signal_counts < 0) or np.any(signal_counts > returned_shots):
        raise ARTIQResultError("ARTIQ signal counts are outside [0, shots]")
    if not np.allclose(signal_counts, np.rint(signal_counts)):
        raise ARTIQResultError("ARTIQ signal counts must be integers")


def _load_json_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise ARTIQResultError(f"ARTIQ {label} must be a string")
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ARTIQResultError(f"ARTIQ {label} is invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ARTIQResultError(f"ARTIQ {label} must contain a mapping")
    return parsed


def _normalize_axis(path: str, raw_values: Any) -> list[float]:
    if isinstance(raw_values, (str, bytes, Mapping)):
        raise ValueError(f"Scan axis '{path}' must be a sequence of numbers")
    try:
        values = list(raw_values)
    except TypeError as exc:
        raise ValueError(f"Scan axis '{path}' must be a sequence of numbers") from exc
    if not values:
        raise ValueError(f"Scan axis '{path}' cannot be empty")
    return [_numeric_value(path, value) for value in values]


def _validate_parameter_path(value: Any) -> str:
    if not isinstance(value, str) or not _BLOCK_PARAMETER_PATH.fullmatch(value):
        raise ValueError(
            f"Block parameter path must use 'block_id.parameter': {value!r}"
        )
    return value


def _numeric_value(path: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Block parameter '{path}' must be numeric")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Block parameter '{path}' must be numeric") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Block parameter '{path}' must be finite")
    return numeric


def _validate_point_count(point_count: int) -> None:
    if point_count <= 0 or point_count > MAX_BLOCK_SCAN_POINTS:
        raise ValueError(
            f"Block scan must contain 1 to {MAX_BLOCK_SCAN_POINTS} expanded points"
        )


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return int(numeric)


def _result_integer(value: Any, label: str) -> int:
    try:
        return _positive_integer(value, label)
    except ValueError as exc:
        raise ARTIQResultError(f"ARTIQ {label} must be a positive integer") from exc


def _non_empty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _new_result_prefix(base: str, target: str, process: str) -> str:
    normalized = base.strip().strip(".")
    if not normalized or not _DATASET_PATH.fullmatch(normalized):
        raise ValueError(f"Invalid result_dataset_prefix: {base!r}")
    parts = (
        normalized,
        _safe_dataset_component(target),
        _safe_dataset_component(process),
        uuid.uuid4().hex[:12],
    )
    return ".".join(parts)


def _safe_dataset_component(value: str) -> str:
    component = _DATASET_COMPONENT.sub("_", value).strip("_")
    if not component:
        raise ValueError(f"Cannot form an ARTIQ dataset component from {value!r}")
    return component


__all__ = [
    "BlockScanPlan",
    "MAX_BLOCK_SCAN_POINTS",
    "build_block_scan",
    "trapped_ion_block_pipeline",
]
