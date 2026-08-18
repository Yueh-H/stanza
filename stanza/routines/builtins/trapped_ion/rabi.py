"""Rabi calibration routine for an allowlisted ARTIQ experiment."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from stanza.integrations.artiq import ARTIQBackend, ARTIQResultError
from stanza.logger.session import LoggerSession
from stanza.routines.builtins.trapped_ion.contracts import (
    CALIBRATION_CONTRAST_SUFFIX,
    CALIBRATION_LAST_RID_SUFFIX,
    CALIBRATION_PI_HALF_TIME_SUFFIX,
    CALIBRATION_PI_TIME_SUFFIX,
    CALIBRATION_R_SQUARED_SUFFIX,
    CALIBRATION_READY_SUFFIX,
    RABI_EXPERIMENT_ALIAS,
    RABI_ROUTINE_NAME,
    RABI_SCAN_CONFIG_ARGUMENT,
    RABI_SCAN_SCHEMA_VERSION,
    RESULT_DONE_SUFFIX,
    RESULT_EXCITED_COUNTS_SUFFIX,
    RESULT_PULSE_DURATIONS_SUFFIX,
    RESULT_RID_SUFFIX,
    RESULT_SHOTS_COMPLETED_SUFFIX,
    RESULT_SHOTS_PER_POINT_SUFFIX,
    RESULT_STATUS_SUFFIX,
)
from stanza.routines.core import RoutineContext, routine

_DATASET_COMPONENT = re.compile(r"[^A-Za-z0-9_-]+")
_DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class RabiFitResult:
    """Parameters from ``P1(t) = A sin²(Bt + C) + D``."""

    pi_time_s: float
    pi_half_time_s: float
    amplitude: float
    angular_frequency_rad_s: float
    phase_rad: float
    offset: float
    r_squared: float
    fitted_probability: np.ndarray

    @property
    def contrast(self) -> float:
        return self.amplitude

    def as_dict(self) -> dict[str, Any]:
        return {
            "pi_time_s": self.pi_time_s,
            "pi_half_time_s": self.pi_half_time_s,
            "amplitude": self.amplitude,
            "angular_frequency_rad_s": self.angular_frequency_rad_s,
            "phase_rad": self.phase_rad,
            "offset": self.offset,
            "r_squared": self.r_squared,
            "fitted_probability": self.fitted_probability.tolist(),
        }


def fit_rabi_oscillation(
    pulse_durations_s: Any,
    excited_probability: Any,
) -> RabiFitResult:
    """Fit a Rabi sin-squared trace using NumPy-only frequency search.

    For each candidate oscillation frequency, the remaining sinusoid
    coefficients are solved by linear least squares.  This keeps the core
    integration usable without adding SciPy to Stanza's base dependencies.
    """
    durations = np.asarray(pulse_durations_s, dtype=float)
    probabilities = np.asarray(excited_probability, dtype=float)
    if durations.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Rabi durations and probabilities must be one-dimensional")
    if durations.shape != probabilities.shape:
        raise ValueError("Rabi durations and probabilities must have equal length")
    if durations.size < 8:
        raise ValueError("Rabi fit requires at least 8 scan points")
    if not np.all(np.isfinite(durations)) or not np.all(np.isfinite(probabilities)):
        raise ValueError("Rabi data must contain only finite values")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("Rabi probabilities must be within [0, 1]")

    order = np.argsort(durations)
    durations = durations[order]
    probabilities = probabilities[order]
    steps = np.diff(durations)
    if np.any(steps <= 0.0):
        raise ValueError("Rabi pulse durations must be unique")
    span = float(np.ptp(durations))
    if span <= 0.0:
        raise ValueError("Rabi pulse-duration span must be positive")
    total_variance = float(np.sum((probabilities - float(np.mean(probabilities))) ** 2))
    if total_variance <= 1e-15:
        raise ValueError("Rabi trace has no measurable contrast")

    median_step = float(np.median(steps))
    minimum_frequency_hz = 0.25 / span
    maximum_frequency_hz = 0.49 / median_step
    if maximum_frequency_hz <= minimum_frequency_hz:
        raise ValueError("Rabi scan grid cannot resolve an oscillation")

    coarse = np.linspace(minimum_frequency_hz, maximum_frequency_hz, 2048)
    best_frequency, best_coefficients, best_residual = _best_frequency_fit(
        durations, probabilities, coarse
    )
    coarse_step = float(coarse[1] - coarse[0])
    lower = max(minimum_frequency_hz, best_frequency - coarse_step)
    upper = min(maximum_frequency_hz, best_frequency + coarse_step)
    fine = np.linspace(lower, upper, 1024)
    best_frequency, best_coefficients, best_residual = _best_frequency_fit(
        durations,
        probabilities,
        fine,
        current=(best_frequency, best_coefficients, best_residual),
    )

    center, cosine_coefficient, sine_coefficient = best_coefficients
    radius = float(np.hypot(cosine_coefficient, sine_coefficient))
    amplitude = 2.0 * radius
    offset = float(center - radius)
    angular_frequency = float(np.pi * best_frequency)
    phase = 0.5 * float(np.arctan2(sine_coefficient, -cosine_coefficient))
    fitted = _sin2_model(durations, amplitude, angular_frequency, phase, offset)
    r_squared = 1.0 - best_residual / total_variance
    pi_half_time, pi_time = _first_rabi_pulse_times(angular_frequency, phase)

    return RabiFitResult(
        pi_time_s=pi_time,
        pi_half_time_s=pi_half_time,
        amplitude=amplitude,
        angular_frequency_rad_s=angular_frequency,
        phase_rad=phase,
        offset=offset,
        r_squared=float(r_squared),
        fitted_probability=fitted,
    )


@routine(name=RABI_ROUTINE_NAME)
def trapped_ion_rabi_calibration(
    ctx: RoutineContext,
    target_ion: str,
    pulse_duration_start_s: float,
    pulse_duration_stop_s: float,
    num_points: int,
    shots_per_point: int,
    experiment_alias: str = RABI_EXPERIMENT_ALIAS,
    result_dataset_prefix: str = "stanza.trapped_ion.rabi",
    min_r_squared: float = 0.8,
    min_contrast: float = 0.1,
    publish_calibration: bool = False,
    calibration_dataset_prefix: str = "calibration.trapped_ion",
    experiment_options: dict[str, Any] | None = None,
    session: LoggerSession | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an ARTIQ Rabi scan, fit the trace, and optionally publish calibration.

    The routine submits a single RID-bound ``scan_config_json`` argument.  The
    allowlisted ARTIQ experiment owns all hardware-specific pulse and readout
    operations and publishes counts under the unique result prefix.
    """
    backend = getattr(ctx.resources, "artiq", None)
    if not isinstance(backend, ARTIQBackend):
        raise TypeError(
            "trapped_ion_rabi_calibration requires an ARTIQBackend resource "
            "named 'artiq'"
        )
    if not target_ion.strip():
        raise ValueError("target_ion cannot be empty")
    if pulse_duration_start_s < 0.0:
        raise ValueError("pulse_duration_start_s cannot be negative")
    if pulse_duration_stop_s <= pulse_duration_start_s:
        raise ValueError("pulse_duration_stop_s must exceed the start")
    if num_points < 8:
        raise ValueError("num_points must be at least 8")
    if shots_per_point <= 0:
        raise ValueError("shots_per_point must be positive")
    if not 0.0 <= min_r_squared <= 1.0:
        raise ValueError("min_r_squared must be within [0, 1]")
    if not 0.0 <= min_contrast <= 1.0:
        raise ValueError("min_contrast must be within [0, 1]")

    backend.validate_target(experiment_alias, target_ion)
    durations = np.linspace(
        float(pulse_duration_start_s),
        float(pulse_duration_stop_s),
        int(num_points),
    )
    run_prefix = _new_result_prefix(result_dataset_prefix, target_ion)
    scan_config = {
        "schema_version": RABI_SCAN_SCHEMA_VERSION,
        "routine": RABI_ROUTINE_NAME,
        "target_ion": target_ion,
        "pulse_durations_s": durations.tolist(),
        "shots_per_point": int(shots_per_point),
        "result_dataset_prefix": run_prefix,
        "experiment_options": dict(experiment_options or {}),
    }
    scan_config_json = json.dumps(
        scan_config, separators=(",", ":"), sort_keys=True, allow_nan=False
    )

    run = backend.run_experiment(
        experiment_alias,
        {RABI_SCAN_CONFIG_ARGUMENT: scan_config_json},
        result_dataset_prefix=run_prefix,
        done_suffix=RESULT_DONE_SUFFIX,
        rid_suffix=RESULT_RID_SUFFIX,
        result_fields={
            "status": RESULT_STATUS_SUFFIX,
            "pulse_durations_s": RESULT_PULSE_DURATIONS_SUFFIX,
            "excited_counts": RESULT_EXCITED_COUNTS_SUFFIX,
            "shots_per_point": RESULT_SHOTS_PER_POINT_SUFFIX,
            "shots_completed": RESULT_SHOTS_COMPLETED_SUFFIX,
        },
    )
    values = run.values
    if str(values["status"]) != "success":
        raise ARTIQResultError(
            f"ARTIQ Rabi experiment returned status={values['status']!r}"
        )

    returned_durations = np.asarray(values["pulse_durations_s"], dtype=float)
    excited_counts = np.asarray(values["excited_counts"], dtype=float)
    returned_shots = int(values["shots_per_point"])
    shots_completed = int(values["shots_completed"])
    _validate_measurement_result(
        requested_durations=durations,
        returned_durations=returned_durations,
        excited_counts=excited_counts,
        requested_shots=shots_per_point,
        returned_shots=returned_shots,
        shots_completed=shots_completed,
    )
    probabilities = excited_counts / returned_shots
    fit = fit_rabi_oscillation(returned_durations, probabilities)

    scan_start = float(np.min(returned_durations))
    scan_limit = float(np.max(returned_durations))
    physically_bounded = (
        0.0 < fit.amplitude <= 1.25
        and -0.25 <= fit.offset <= 1.0
        and fit.offset + fit.amplitude <= 1.25
        and fit.pi_time_s > 0.0
        and scan_start <= fit.pi_time_s <= scan_limit
    )
    accepted = bool(
        fit.r_squared >= min_r_squared
        and fit.contrast >= min_contrast
        and physically_bounded
    )

    if session is not None:
        session.log_sweep(
            "trapped_ion_rabi_trace",
            returned_durations,
            probabilities,
            "pulse duration (s)",
            "excited-state probability",
            metadata={"rid": run.rid, "target_ion": target_ion},
        )
        session.log_analysis(
            "trapped_ion_rabi_fit",
            {**fit.as_dict(), "accepted": accepted},
            metadata={"rid": run.rid, "target_ion": target_ion},
        )

    calibration_keys: dict[str, Any] = {}
    if publish_calibration:
        calibration_keys = _calibration_dataset_values(
            calibration_dataset_prefix,
            target_ion,
            run.rid,
            fit,
            accepted,
        )
        backend.set_datasets(calibration_keys)

    return {
        "rid": run.rid,
        "target_ion": target_ion,
        "result_dataset_prefix": run.result_dataset_prefix,
        "pulse_durations_s": returned_durations.tolist(),
        "excited_counts": excited_counts.astype(int).tolist(),
        "excited_probability": probabilities.tolist(),
        "shots_per_point": returned_shots,
        "shots_completed": shots_completed,
        "fit": fit.as_dict(),
        "accepted": accepted,
        "published_calibration_datasets": calibration_keys,
    }


def _best_frequency_fit(
    durations: np.ndarray,
    probabilities: np.ndarray,
    candidates_hz: np.ndarray,
    *,
    current: tuple[float, np.ndarray, float] | None = None,
) -> tuple[float, np.ndarray, float]:
    if current is None:
        best_frequency = float(candidates_hz[0])
        best_coefficients = np.zeros(3, dtype=float)
        best_residual = float("inf")
    else:
        best_frequency, best_coefficients, best_residual = current

    for frequency in candidates_hz:
        angle = 2.0 * np.pi * float(frequency) * durations
        design = np.column_stack(
            (np.ones(durations.size), np.cos(angle), np.sin(angle))
        )
        coefficients, _, _, _ = np.linalg.lstsq(design, probabilities, rcond=None)
        residual = float(np.sum((probabilities - design @ coefficients) ** 2))
        if residual < best_residual:
            best_frequency = float(frequency)
            best_coefficients = coefficients
            best_residual = residual
    return best_frequency, best_coefficients, best_residual


def _sin2_model(
    durations: np.ndarray,
    amplitude: float,
    angular_frequency: float,
    phase: float,
    offset: float,
) -> np.ndarray:
    return amplitude * np.sin(angular_frequency * durations + phase) ** 2 + offset


def _first_rabi_pulse_times(
    angular_frequency: float, phase: float
) -> tuple[float, float]:
    if angular_frequency <= 0.0:
        raise ValueError("Rabi angular frequency must be positive")
    phase0 = phase % np.pi

    def first(target: float) -> float:
        delta = (target - phase0) % np.pi
        if np.isclose(delta, np.pi, rtol=0.0, atol=1e-12):
            delta = 0.0
        return float(delta / angular_frequency)

    return first(np.pi / 4.0), first(np.pi / 2.0)


def _validate_measurement_result(
    *,
    requested_durations: np.ndarray,
    returned_durations: np.ndarray,
    excited_counts: np.ndarray,
    requested_shots: int,
    returned_shots: int,
    shots_completed: int,
) -> None:
    if returned_durations.ndim != 1 or excited_counts.ndim != 1:
        raise ARTIQResultError("ARTIQ Rabi result arrays must be one-dimensional")
    if returned_durations.shape != requested_durations.shape:
        raise ARTIQResultError("ARTIQ Rabi result has the wrong number of scan points")
    if excited_counts.shape != requested_durations.shape:
        raise ARTIQResultError("ARTIQ Rabi counts have the wrong number of scan points")
    if not np.allclose(returned_durations, requested_durations, rtol=1e-12, atol=1e-15):
        raise ARTIQResultError("ARTIQ Rabi result scan axis differs from the request")
    if returned_shots != requested_shots:
        raise ARTIQResultError(
            "ARTIQ Rabi result shots_per_point differs from the request"
        )
    expected_completed = requested_shots * requested_durations.size
    if shots_completed != expected_completed:
        raise ARTIQResultError(
            f"ARTIQ Rabi result completed {shots_completed} shots; "
            f"expected {expected_completed}"
        )
    if not np.all(np.isfinite(excited_counts)):
        raise ARTIQResultError("ARTIQ Rabi counts must be finite")
    if np.any(excited_counts < 0) or np.any(excited_counts > returned_shots):
        raise ARTIQResultError("ARTIQ Rabi excited counts are outside [0, shots]")
    if not np.allclose(excited_counts, np.rint(excited_counts)):
        raise ARTIQResultError("ARTIQ Rabi excited counts must be integers")


def _new_result_prefix(base: str, target_ion: str) -> str:
    validated_base = _validate_dataset_path(base, "result_dataset_prefix")
    target_component = _safe_dataset_component(target_ion)
    return f"{validated_base}.{target_component}.{uuid.uuid4().hex[:12]}"


def _safe_dataset_component(value: str) -> str:
    component = _DATASET_COMPONENT.sub("_", value.strip()).strip("_")
    if not component:
        raise ValueError(f"Cannot form an ARTIQ dataset component from {value!r}")
    return component


def _calibration_dataset_values(
    prefix: str,
    target_ion: str,
    rid: int,
    fit: RabiFitResult,
    accepted: bool,
) -> dict[str, Any]:
    validated_prefix = _validate_dataset_path(prefix, "calibration_dataset_prefix")
    base = f"{validated_prefix}.{_safe_dataset_component(target_ion)}.rabi"
    values: dict[str, Any] = {
        f"{base}.{CALIBRATION_READY_SUFFIX}": accepted,
        f"{base}.{CALIBRATION_LAST_RID_SUFFIX}": rid,
        f"{base}.{CALIBRATION_R_SQUARED_SUFFIX}": fit.r_squared,
        f"{base}.{CALIBRATION_CONTRAST_SUFFIX}": fit.contrast,
    }
    if accepted:
        values[f"{base}.{CALIBRATION_PI_TIME_SUFFIX}"] = fit.pi_time_s
        values[f"{base}.{CALIBRATION_PI_HALF_TIME_SUFFIX}"] = fit.pi_half_time_s
    return values


def _validate_dataset_path(value: str, label: str) -> str:
    normalized = value.strip().strip(".")
    if not normalized or not _DATASET_PATH.fullmatch(normalized):
        raise ValueError(f"Invalid {label}: {value!r}")
    return normalized


__all__ = [
    "RabiFitResult",
    "fit_rabi_oscillation",
    "trapped_ion_rabi_calibration",
]
