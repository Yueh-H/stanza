"""Generic trapped-ion parameter scans through an allowlisted ARTIQ process."""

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
    PARAMETER_AMPLITUDE,
    PARAMETER_DURATION,
    PARAMETER_FREQUENCY,
    PARAMETER_SCAN_CONFIG_ARGUMENT,
    PARAMETER_SCAN_EXPERIMENT_ALIAS,
    PARAMETER_SCAN_FIELDS,
    PARAMETER_SCAN_MODE_CARTESIAN,
    PARAMETER_SCAN_MODE_ZIP,
    PARAMETER_SCAN_ROUTINE_NAME,
    PARAMETER_SCAN_SCHEMA_VERSION,
    RESULT_DONE_SUFFIX,
    RESULT_PROCESS_SUFFIX,
    RESULT_RID_SUFFIX,
    RESULT_SCAN_POINTS_JSON_SUFFIX,
    RESULT_SHOTS_COMPLETED_SUFFIX,
    RESULT_SHOTS_PER_POINT_SUFFIX,
    RESULT_SIGNAL_COUNTS_SUFFIX,
    RESULT_STATUS_SUFFIX,
    RESULT_TARGET_ION_SUFFIX,
)
from stanza.routines.core import RoutineContext, routine

MAX_PARAMETER_SCAN_POINTS = 10_000

_DATASET_COMPONENT = re.compile(r"[^A-Za-z0-9_-]+")
_DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_VALID_SCAN_MODES = {PARAMETER_SCAN_MODE_CARTESIAN, PARAMETER_SCAN_MODE_ZIP}


@dataclass(frozen=True)
class ParameterScanPlan:
    """Validated and deterministically expanded parameter scan."""

    scan_mode: str
    scan_axes: dict[str, list[float]]
    fixed_parameters: dict[str, float]
    scan_points: list[dict[str, float]]

    @property
    def num_points(self) -> int:
        return len(self.scan_points)


def build_parameter_scan(
    scan_axes: Mapping[str, Any],
    fixed_parameters: Mapping[str, Any] | None = None,
    *,
    scan_mode: str = PARAMETER_SCAN_MODE_CARTESIAN,
) -> ParameterScanPlan:
    """Validate and expand amp/frequency/duration/phase scan coordinates.

    ``cartesian`` generates the product of all axis values. ``zip`` walks all
    axes in lock-step and therefore requires equal axis lengths. Parameters not
    present in ``scan_axes`` must be supplied in ``fixed_parameters``.
    """
    if not isinstance(scan_mode, str):
        raise ValueError("scan_mode must be a string")
    mode = scan_mode.strip().lower()
    if mode not in _VALID_SCAN_MODES:
        allowed = ", ".join(sorted(_VALID_SCAN_MODES))
        raise ValueError(f"scan_mode must be one of: {allowed}")
    if not isinstance(scan_axes, Mapping) or not scan_axes:
        raise ValueError("scan_axes must be a non-empty mapping")
    if fixed_parameters is None:
        fixed_parameters = {}
    if not isinstance(fixed_parameters, Mapping):
        raise ValueError("fixed_parameters must be a mapping")

    all_names = [*scan_axes, *fixed_parameters]
    if any(not isinstance(name, str) for name in all_names):
        raise ValueError("scan parameter names must be strings")
    canonical = set(PARAMETER_SCAN_FIELDS)
    axis_names = set(scan_axes)
    fixed_names = set(fixed_parameters)
    unknown = sorted((axis_names | fixed_names) - canonical)
    if unknown:
        raise ValueError(f"Unknown scan parameters: {', '.join(unknown)}")
    overlap = sorted(axis_names & fixed_names)
    if overlap:
        raise ValueError(
            "Parameters cannot be both scanned and fixed: " + ", ".join(overlap)
        )
    missing = sorted(canonical - axis_names - fixed_names)
    if missing:
        raise ValueError(
            "Every scan point requires amplitude, frequency_hz, duration_s, "
            f"and phase_rad; missing: {', '.join(missing)}"
        )

    normalized_axes = {
        name: _normalize_axis_values(name, scan_axes[name])
        for name in PARAMETER_SCAN_FIELDS
        if name in scan_axes
    }
    normalized_fixed = {
        name: _normalize_parameter_value(name, fixed_parameters[name])
        for name in PARAMETER_SCAN_FIELDS
        if name in fixed_parameters
    }
    axis_order = list(normalized_axes)
    coordinates: Iterable[tuple[float, ...]]

    if mode == PARAMETER_SCAN_MODE_CARTESIAN:
        point_count = math.prod(len(normalized_axes[name]) for name in axis_order)
        _validate_point_count(point_count)
        coordinates = itertools.product(*(normalized_axes[name] for name in axis_order))
    else:
        lengths = {len(values) for values in normalized_axes.values()}
        if len(lengths) != 1:
            raise ValueError("zip scan axes must have equal lengths")
        point_count = lengths.pop()
        _validate_point_count(point_count)
        coordinates = zip(*(normalized_axes[name] for name in axis_order), strict=True)

    points: list[dict[str, float]] = []
    for coordinate in coordinates:
        values = {**normalized_fixed, **dict(zip(axis_order, coordinate, strict=True))}
        points.append({name: values[name] for name in PARAMETER_SCAN_FIELDS})

    return ParameterScanPlan(
        scan_mode=mode,
        scan_axes=normalized_axes,
        fixed_parameters=normalized_fixed,
        scan_points=points,
    )


@routine(name=PARAMETER_SCAN_ROUTINE_NAME)
def trapped_ion_parameter_scan(
    ctx: RoutineContext,
    target_ion: str,
    process: str,
    scan_axes: dict[str, Any],
    shots_per_point: int,
    fixed_parameters: dict[str, Any] | None = None,
    scan_mode: str = PARAMETER_SCAN_MODE_CARTESIAN,
    experiment_alias: str = PARAMETER_SCAN_EXPERIMENT_ALIAS,
    result_dataset_prefix: str = "stanza.trapped_ion.parameter_scan",
    experiment_options: dict[str, Any] | None = None,
    session: LoggerSession | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run any allowed pulse process over amp/frequency/time/phase points.

    The routine controls scan construction and result validation. The
    allowlisted ARTIQ experiment owns the physical sequence and maps each
    canonical point to laboratory devices.
    """
    backend = getattr(ctx.resources, "artiq", None)
    if not isinstance(backend, ARTIQBackend):
        raise TypeError(
            "trapped_ion_parameter_scan requires an ARTIQBackend resource named 'artiq'"
        )
    if not isinstance(target_ion, str):
        raise ValueError("target_ion must be a string")
    if not isinstance(process, str):
        raise ValueError("process must be a string")
    target = target_ion.strip()
    process_name = process.strip()
    if not target:
        raise ValueError("target_ion cannot be empty")
    if not process_name:
        raise ValueError("process cannot be empty")
    shots = _input_positive_integer(shots_per_point, "shots_per_point")

    backend.validate_target(experiment_alias, target)
    backend.validate_process(experiment_alias, process_name)
    plan = build_parameter_scan(
        scan_axes,
        fixed_parameters,
        scan_mode=scan_mode,
    )
    run_prefix = _new_result_prefix(result_dataset_prefix, target, process_name)
    scan_config = {
        "schema_version": PARAMETER_SCAN_SCHEMA_VERSION,
        "routine": PARAMETER_SCAN_ROUTINE_NAME,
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
        scan_config_json = _canonical_json(scan_config)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"parameter scan request is not JSON serializable: {exc}"
        ) from exc

    run = backend.run_experiment(
        experiment_alias,
        {PARAMETER_SCAN_CONFIG_ARGUMENT: scan_config_json},
        result_dataset_prefix=run_prefix,
        done_suffix=RESULT_DONE_SUFFIX,
        rid_suffix=RESULT_RID_SUFFIX,
        result_fields={
            "status": RESULT_STATUS_SUFFIX,
            "process": RESULT_PROCESS_SUFFIX,
            "target_ion": RESULT_TARGET_ION_SUFFIX,
            "scan_points_json": RESULT_SCAN_POINTS_JSON_SUFFIX,
            "signal_counts": RESULT_SIGNAL_COUNTS_SUFFIX,
            "shots_per_point": RESULT_SHOTS_PER_POINT_SUFFIX,
            "shots_completed": RESULT_SHOTS_COMPLETED_SUFFIX,
        },
    )
    values = run.values
    if str(values["status"]) != "success":
        raise ARTIQResultError(
            f"ARTIQ parameter scan returned status={values['status']!r}"
        )
    if not isinstance(values["process"], str) or values["process"] != process_name:
        raise ARTIQResultError(
            "ARTIQ parameter scan returned a different process identity"
        )
    if not isinstance(values["target_ion"], str) or values["target_ion"] != target:
        raise ARTIQResultError(
            "ARTIQ parameter scan returned a different target identity"
        )

    returned_points = _parse_returned_scan_points(values["scan_points_json"])
    _validate_returned_points(plan.scan_points, returned_points)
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
    signal_probability = signal_counts / returned_shots

    if session is not None:
        session.log_sweep(
            "trapped_ion_parameter_scan",
            np.arange(plan.num_points),
            signal_probability,
            "scan point index",
            "signal probability",
            metadata={
                "rid": run.rid,
                "target_ion": target,
                "process": process_name,
                "scan_mode": plan.scan_mode,
                "scan_axes": plan.scan_axes,
                "fixed_parameters": plan.fixed_parameters,
            },
        )

    return {
        "rid": run.rid,
        "target_ion": target,
        "process": process_name,
        "result_dataset_prefix": run.result_dataset_prefix,
        "scan_mode": plan.scan_mode,
        "scan_axes": plan.scan_axes,
        "fixed_parameters": plan.fixed_parameters,
        "scan_points": returned_points,
        "signal_counts": signal_counts.astype(int).tolist(),
        "signal_probability": signal_probability.tolist(),
        "shots_per_point": returned_shots,
        "shots_completed": shots_completed,
    }


def _normalize_axis_values(parameter: str, raw_values: Any) -> list[float]:
    if isinstance(raw_values, (str, bytes, Mapping)):
        raise ValueError(f"Scan axis '{parameter}' must be a sequence of numbers")
    try:
        values = list(raw_values)
    except TypeError as exc:
        raise ValueError(
            f"Scan axis '{parameter}' must be a sequence of numbers"
        ) from exc
    if not values:
        raise ValueError(f"Scan axis '{parameter}' cannot be empty")
    return [_normalize_parameter_value(parameter, value) for value in values]


def _normalize_parameter_value(parameter: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Parameter '{parameter}' must be numeric, not boolean")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{parameter}' must be numeric") from exc
    if not math.isfinite(normalized):
        raise ValueError(f"Parameter '{parameter}' must be finite")
    if parameter == PARAMETER_AMPLITUDE and not 0.0 <= normalized <= 1.0:
        raise ValueError("amplitude must be normalized within [0, 1]")
    if parameter == PARAMETER_FREQUENCY and normalized <= 0.0:
        raise ValueError("frequency_hz must be positive")
    if parameter == PARAMETER_DURATION and normalized < 0.0:
        raise ValueError("duration_s cannot be negative")
    if parameter not in PARAMETER_SCAN_FIELDS:
        raise ValueError(f"Unknown scan parameter: {parameter}")
    return normalized


def _validate_point_count(point_count: int) -> None:
    if point_count <= 0:
        raise ValueError("parameter scan must contain at least one point")
    if point_count > MAX_PARAMETER_SCAN_POINTS:
        raise ValueError(
            f"parameter scan has {point_count} points; maximum is "
            f"{MAX_PARAMETER_SCAN_POINTS}"
        )


def _parse_returned_scan_points(value: Any) -> list[dict[str, float]]:
    if not isinstance(value, str):
        raise ARTIQResultError("ARTIQ scan_points_json dataset must be a string")
    try:
        raw_points = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ARTIQResultError("ARTIQ scan_points_json is invalid JSON") from exc
    if not isinstance(raw_points, list):
        raise ARTIQResultError("ARTIQ scan_points_json must contain a list")
    if len(raw_points) > MAX_PARAMETER_SCAN_POINTS:
        raise ARTIQResultError("ARTIQ returned too many parameter scan points")

    points: list[dict[str, float]] = []
    expected_fields = set(PARAMETER_SCAN_FIELDS)
    for index, raw_point in enumerate(raw_points):
        if not isinstance(raw_point, dict) or set(raw_point) != expected_fields:
            raise ARTIQResultError(
                f"ARTIQ scan point {index} does not contain the canonical fields"
            )
        try:
            point = {
                name: _normalize_parameter_value(name, raw_point[name])
                for name in PARAMETER_SCAN_FIELDS
            }
        except ValueError as exc:
            raise ARTIQResultError(f"Invalid ARTIQ scan point {index}: {exc}") from exc
        points.append(point)
    return points


def _validate_returned_points(
    requested: list[dict[str, float]],
    returned: list[dict[str, float]],
) -> None:
    if len(returned) != len(requested):
        raise ARTIQResultError("ARTIQ returned the wrong number of parameter points")
    for index, (requested_point, returned_point) in enumerate(
        zip(requested, returned, strict=True)
    ):
        for parameter in PARAMETER_SCAN_FIELDS:
            if not np.isclose(
                returned_point[parameter],
                requested_point[parameter],
                rtol=1e-12,
                atol=1e-15,
            ):
                raise ARTIQResultError(
                    f"ARTIQ scan point {index} changed parameter '{parameter}'"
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
        raise ARTIQResultError(
            "ARTIQ parameter scan shots_per_point differs from the request"
        )
    expected_completed = requested_shots * point_count
    if shots_completed != expected_completed:
        raise ARTIQResultError(
            f"ARTIQ parameter scan completed {shots_completed} shots; "
            f"expected {expected_completed}"
        )
    if not np.all(np.isfinite(signal_counts)):
        raise ARTIQResultError("ARTIQ signal counts must be finite")
    if np.any(signal_counts < 0) or np.any(signal_counts > returned_shots):
        raise ARTIQResultError("ARTIQ signal counts are outside [0, shots]")
    if not np.allclose(signal_counts, np.rint(signal_counts)):
        raise ARTIQResultError("ARTIQ signal counts must be integers")


def _result_integer(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ARTIQResultError(f"ARTIQ {label} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ARTIQResultError(f"ARTIQ {label} must be an integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ARTIQResultError(f"ARTIQ {label} must be an integer")
    return int(numeric)


def _input_positive_integer(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return int(numeric)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _new_result_prefix(base: str, target: str, process: str) -> str:
    validated_base = _validate_dataset_path(base, "result_dataset_prefix")
    return ".".join(
        (
            validated_base,
            _safe_dataset_component(target),
            _safe_dataset_component(process),
            uuid.uuid4().hex[:12],
        )
    )


def _safe_dataset_component(value: str) -> str:
    component = _DATASET_COMPONENT.sub("_", value.strip()).strip("_")
    if not component:
        raise ValueError(f"Cannot form an ARTIQ dataset component from {value!r}")
    return component


def _validate_dataset_path(value: str, label: str) -> str:
    normalized = value.strip().strip(".")
    if not normalized or not _DATASET_PATH.fullmatch(normalized):
        raise ValueError(f"Invalid {label}: {value!r}")
    return normalized


__all__ = [
    "MAX_PARAMETER_SCAN_POINTS",
    "ParameterScanPlan",
    "build_parameter_scan",
    "trapped_ion_parameter_scan",
]
