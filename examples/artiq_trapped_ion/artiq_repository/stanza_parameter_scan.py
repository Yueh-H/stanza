"""No-hardware ARTIQ contract simulator for generic pulse-parameter scans.

The experiment deliberately exposes only named process handlers. A laboratory
version should replace ``_demo_pulse_response`` with fixed host/kernel methods
that configure DDS/laser/readout devices from the four canonical point values.
"""

import json
import math
import re

import numpy as np
from artiq.experiment import EnvExperiment, StringValue

PARAMETERS = ("amplitude", "frequency_hz", "duration_s", "phase_rad")
ALLOWED_PROCESSES = {"demo_pulse_response"}
ALLOWED_TARGETS = {"ion_0", "ion_1"}
MAX_SCAN_POINTS = 10_000
DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class StanzaParameterScan(EnvExperiment):
    """Execute an allowlisted process for each canonical parameter point."""

    def build(self):
        self.setattr_device("scheduler")
        self.setattr_argument("scan_config_json", StringValue("{}"))

    def prepare(self):
        config = json.loads(self.scan_config_json)
        if config.get("schema_version") != 1:
            raise ValueError("unsupported scan_config_json schema_version")
        if config.get("routine") != "trapped_ion_parameter_scan":
            raise ValueError("unexpected scan routine")

        self.process = str(config["process"])
        self.target_ion = str(config["target_ion"])
        self.shots_per_point = self._positive_integer(
            config["shots_per_point"], "shots_per_point"
        )
        self.result_dataset_prefix = str(config["result_dataset_prefix"])
        self.options = dict(config.get("experiment_options") or {})
        self.scan_points = self._validate_scan_points(config["scan_points"])

        if self.process not in ALLOWED_PROCESSES:
            raise ValueError(f"process is not allowlisted: {self.process}")
        if self.target_ion not in ALLOWED_TARGETS:
            raise ValueError(f"target is not allowlisted: {self.target_ion}")
        if not DATASET_PATH.fullmatch(self.result_dataset_prefix):
            raise ValueError("invalid result_dataset_prefix")

    def run(self):
        prefix = self.result_dataset_prefix
        self.set_dataset(f"{prefix}.done", False, broadcast=True, archive=False)
        self.set_dataset(
            f"{prefix}.rid", int(self.scheduler.rid), broadcast=True, archive=False
        )
        status = "failed"
        try:
            probabilities = np.asarray(
                [self._run_process(point) for point in self.scan_points],
                dtype=float,
            )
            if not np.all(np.isfinite(probabilities)):
                raise ValueError("simulated probabilities must be finite")
            if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
                raise ValueError("simulated probabilities leave [0, 1]")
            signal_counts = np.rint(probabilities * self.shots_per_point).astype(
                np.int64
            )

            self.set_dataset(
                f"{prefix}.process", self.process, broadcast=True, archive=False
            )
            self.set_dataset(
                f"{prefix}.target_ion",
                self.target_ion,
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.scan_points_json",
                json.dumps(
                    self.scan_points,
                    separators=(",", ":"),
                    sort_keys=True,
                    allow_nan=False,
                ),
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.signal_counts",
                signal_counts,
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.shots_per_point",
                self.shots_per_point,
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.shots_completed",
                int(self.shots_per_point * len(self.scan_points)),
                broadcast=True,
                archive=False,
            )
            status = "success"
        finally:
            self.set_dataset(f"{prefix}.status", status, broadcast=True, archive=False)
            self.set_dataset(f"{prefix}.done", True, broadcast=True, archive=False)

    def _run_process(self, point):
        if self.process == "demo_pulse_response":
            return self._demo_pulse_response(point)
        raise ValueError(f"no handler for process: {self.process}")

    def _demo_pulse_response(self, point):
        """Return a deterministic four-parameter response, not hardware data."""
        resonance_hz = float(
            self.options.get("simulation_resonance_frequency_hz", 100e6)
        )
        full_scale_rabi_rate_hz = float(
            self.options.get("simulation_full_scale_rabi_rate_hz", 80e3)
        )
        contrast = float(self.options.get("simulation_contrast", 0.9))
        offset = float(self.options.get("simulation_offset", 0.05))
        if full_scale_rabi_rate_hz <= 0.0:
            raise ValueError("simulation_full_scale_rabi_rate_hz must be positive")

        drive_rate_hz = point["amplitude"] * full_scale_rabi_rate_hz
        detuning_hz = point["frequency_hz"] - resonance_hz
        effective_rate_hz = math.hypot(drive_rate_hz, detuning_hz)
        if effective_rate_hz == 0.0:
            response = 0.0
        else:
            coupling = (drive_rate_hz / effective_rate_hz) ** 2
            angle = (
                math.pi * effective_rate_hz * point["duration_s"]
                + 0.5 * point["phase_rad"]
            )
            response = coupling * math.sin(angle) ** 2
        return offset + contrast * response

    @staticmethod
    def _validate_scan_points(raw_points):
        if not isinstance(raw_points, list) or not raw_points:
            raise ValueError("scan_points must be a non-empty list")
        if len(raw_points) > MAX_SCAN_POINTS:
            raise ValueError("scan_points exceeds the safety limit")

        points = []
        expected = set(PARAMETERS)
        for index, raw_point in enumerate(raw_points):
            if not isinstance(raw_point, dict) or set(raw_point) != expected:
                raise ValueError(f"scan point {index} has non-canonical fields")
            point = {
                parameter: StanzaParameterScan._parameter_value(
                    parameter, raw_point[parameter]
                )
                for parameter in PARAMETERS
            }
            points.append(point)
        return points

    @staticmethod
    def _parameter_value(parameter, value):
        if isinstance(value, bool):
            raise ValueError(f"{parameter} must be numeric")
        normalized = float(value)
        if not math.isfinite(normalized):
            raise ValueError(f"{parameter} must be finite")
        if parameter == "amplitude" and not 0.0 <= normalized <= 1.0:
            raise ValueError("amplitude must be within [0, 1]")
        if parameter == "frequency_hz" and normalized <= 0.0:
            raise ValueError("frequency_hz must be positive")
        if parameter == "duration_s" and normalized < 0.0:
            raise ValueError("duration_s cannot be negative")
        return normalized

    @staticmethod
    def _positive_integer(value, label):
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a positive integer")
        normalized = float(value)
        if (
            not math.isfinite(normalized)
            or not normalized.is_integer()
            or normalized <= 0
        ):
            raise ValueError(f"{label} must be a positive integer")
        return int(normalized)
