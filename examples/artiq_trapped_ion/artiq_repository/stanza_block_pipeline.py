"""No-hardware ARTIQ executor for composable trapped-ion Block pipelines.

The adjacent ``block_pipeline.json`` is master-local: it owns process order,
Block parameter bounds, and logical device bindings. This reference executor
simulates the handlers and never resolves or drives those device names.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
from artiq.experiment import EnvExperiment, StringValue

MAX_SCAN_POINTS = 10_000
PARAMETER_PATH = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$")
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEVICE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
CADENCES = {"per_run", "per_point", "per_shot"}


class StanzaBlockPipeline(EnvExperiment):
    """Execute one allowlisted cooling/gate/detection process per scan point."""

    def build(self):
        self.setattr_device("scheduler")
        self.setattr_argument("scan_config_json", StringValue("{}"))

    def prepare(self):
        request = json.loads(self.scan_config_json)
        if request.get("schema_version") != 1:
            raise ValueError("unsupported Block pipeline schema_version")
        if request.get("routine") != "trapped_ion_block_pipeline":
            raise ValueError("unexpected Block pipeline routine")

        self.process = self._identifier(request.get("process"), "process")
        self.target_ion = self._identifier(request.get("target_ion"), "target_ion")
        self.shots_per_point = self._positive_integer(
            request.get("shots_per_point"), "shots_per_point"
        )
        self.result_dataset_prefix = str(request.get("result_dataset_prefix", ""))
        if not DATASET_PATH.fullmatch(self.result_dataset_prefix):
            raise ValueError("invalid result_dataset_prefix")
        if request.get("scan_mode") not in {"cartesian", "zip"}:
            raise ValueError("invalid scan_mode")

        manifest = self._load_manifest()
        if self.target_ion not in manifest.get("allowed_targets", []):
            raise ValueError(f"target is not allowlisted: {self.target_ion}")
        process_blocks = manifest.get("processes", {}).get(self.process)
        if not isinstance(process_blocks, list) or not process_blocks:
            raise ValueError(f"process is not allowlisted: {self.process}")

        self.blocks = manifest.get("blocks")
        if not isinstance(self.blocks, dict):
            raise ValueError("Block manifest must contain a blocks mapping")
        self.process_blocks = [
            self._identifier(block_id, "Block id") for block_id in process_blocks
        ]
        if len(set(self.process_blocks)) != len(self.process_blocks):
            raise ValueError("process cannot contain duplicate Block ids")

        self.execution_plan = self._build_execution_plan()
        self.scan_points = self._validate_scan_points(request.get("scan_points"))
        self.resolved_points = [
            self._resolve_point(point) for point in self.scan_points
        ]
        simulation = manifest.get("simulation", {})
        if not isinstance(simulation, dict):
            raise ValueError("manifest simulation settings must be a mapping")
        self.simulation = simulation

    def run(self):
        prefix = self.result_dataset_prefix
        self.set_dataset(f"{prefix}.done", False, broadcast=True, archive=False)
        self.set_dataset(
            f"{prefix}.rid", int(self.scheduler.rid), broadcast=True, archive=False
        )
        status = "failed"
        try:
            probabilities = np.asarray(
                [self._simulate_pipeline(point) for point in self.resolved_points],
                dtype=float,
            )
            if not np.all(np.isfinite(probabilities)):
                raise ValueError("simulated detection probabilities must be finite")
            if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
                raise ValueError("simulated detection probabilities leave [0, 1]")
            counts = np.rint(probabilities * self.shots_per_point).astype(np.int64)

            execution_plan = {
                "process": self.process,
                "target_ion": self.target_ion,
                "blocks": self.execution_plan,
            }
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
                f"{prefix}.execution_plan_json",
                self._canonical_json(execution_plan),
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.scan_points_json",
                self._canonical_json(self.scan_points),
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.signal_counts", counts, broadcast=True, archive=False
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
            # A hardware implementation must also turn every bound DDS off here.
            self.set_dataset(f"{prefix}.status", status, broadcast=True, archive=False)
            self.set_dataset(f"{prefix}.done", True, broadcast=True, archive=False)

    def _build_execution_plan(self):
        plan = []
        for block_id in self.process_blocks:
            block = self.blocks.get(block_id)
            if not isinstance(block, dict):
                raise ValueError(f"missing Block definition: {block_id}")
            block_type = self._identifier(block.get("type"), f"{block_id}.type")
            cadence = block.get("cadence")
            if cadence not in CADENCES:
                raise ValueError(f"invalid cadence for Block: {block_id}")
            bindings = self._validate_bindings(block_id, block.get("bindings"))
            parameters = block.get("parameters")
            if not isinstance(parameters, dict):
                raise ValueError(f"Block {block_id} must define parameters")
            for parameter, definition in parameters.items():
                self._identifier(parameter, f"{block_id} parameter")
                if not isinstance(definition, dict):
                    raise ValueError(
                        f"Block parameter definition must be a mapping: "
                        f"{block_id}.{parameter}"
                    )
                self._parameter_value(
                    f"{block_id}.{parameter}", definition.get("default"), definition
                )
            plan.append(
                {
                    "id": block_id,
                    "type": block_type,
                    "cadence": cadence,
                    "bindings": bindings,
                }
            )
        return plan

    def _resolve_point(self, overrides):
        resolved = {}
        for block_id in self.process_blocks:
            parameters = self.blocks[block_id]["parameters"]
            resolved[block_id] = {
                parameter: self._parameter_value(
                    f"{block_id}.{parameter}", definition["default"], definition
                )
                for parameter, definition in parameters.items()
            }

        for path, value in overrides.items():
            block_id, parameter = path.split(".", 1)
            if block_id not in resolved:
                raise ValueError(
                    f"scan path references a Block outside process: {path}"
                )
            definitions = self.blocks[block_id]["parameters"]
            if parameter not in definitions:
                raise ValueError(f"unknown Block parameter: {path}")
            resolved[block_id][parameter] = self._parameter_value(
                path, value, definitions[parameter]
            )
        return resolved

    def _simulate_pipeline(self, resolved):
        state = {
            "precooled": False,
            "doppler_cooled": False,
            "sideband_cooled": False,
            "initialized": False,
            "gated": False,
            "excitation_probability": 0.0,
        }
        detected = None
        for block_id in self.process_blocks:
            block_type = self.blocks[block_id]["type"]
            parameters = resolved[block_id]
            if block_type == "precooling":
                state["precooled"] = True
            elif block_type == "doppler_cooling":
                self._require(state["precooled"], "Doppler cooling requires precooling")
                state["doppler_cooled"] = True
            elif block_type == "sideband_cooling":
                self._require(
                    state["doppler_cooled"],
                    "sideband cooling requires Doppler cooling",
                )
                state["sideband_cooled"] = True
            elif block_type == "state_init":
                self._require(
                    state["sideband_cooled"], "state initialization requires cooling"
                )
                state["initialized"] = True
            elif block_type == "single_qubit_gate":
                self._require(state["initialized"], "gate requires initialization")
                state["excitation_probability"] = self._single_qubit(parameters)
                state["gated"] = True
            elif block_type == "ms_gate":
                self._require(state["initialized"], "gate requires initialization")
                state["excitation_probability"] = self._ms_gate(parameters)
                state["gated"] = True
            elif block_type == "detection":
                self._require(state["gated"], "detection requires a gate operation")
                detected = self._detection(state["excitation_probability"])
            else:
                raise ValueError(f"no simulator handler for Block type: {block_type}")
        if detected is None:
            raise ValueError("process did not execute a detection Block")
        return detected

    def _single_qubit(self, parameters):
        resonance_hz = float(self.simulation.get("single_qubit_resonance_hz", 100e6))
        full_rate_hz = float(self.simulation.get("single_qubit_rabi_rate_hz", 80e3))
        drive_rate_hz = parameters["amplitude"] * full_rate_hz
        detuning_hz = parameters["frequency_hz"] - resonance_hz
        effective_rate_hz = math.hypot(drive_rate_hz, detuning_hz)
        if effective_rate_hz == 0.0:
            return 0.0
        coupling = (drive_rate_hz / effective_rate_hz) ** 2
        angle = (
            math.pi * effective_rate_hz * parameters["duration_s"]
            + 0.5 * parameters["phase_rad"]
        )
        return coupling * math.sin(angle) ** 2

    def _ms_gate(self, parameters):
        carrier = parameters["carrier_frequency_hz"]
        mode = parameters["mode_frequency_hz"]
        detuning = parameters["detuning_hz"]
        red_frequency_hz = carrier - mode - detuning
        blue_frequency_hz = carrier + mode + detuning
        if red_frequency_hz <= 0.0 or blue_frequency_hz <= 0.0:
            raise ValueError("derived MS tone frequency must be positive")

        red_amplitude = parameters["red_amplitude"]
        blue_amplitude = parameters["blue_amplitude"]
        amplitude_sum = red_amplitude + blue_amplitude
        if amplitude_sum == 0.0:
            return 0.0
        balance = 2.0 * math.sqrt(red_amplitude * blue_amplitude) / amplitude_sum
        gate_rate_hz = float(self.simulation.get("ms_gate_rate_hz", 25e3))
        effective_rate_hz = gate_rate_hz * math.sqrt(red_amplitude * blue_amplitude)
        detuning_envelope = math.exp(-((detuning / 50e3) ** 2))
        angle = (
            math.pi * effective_rate_hz * parameters["duration_s"]
            + 0.5 * parameters["spin_phase_rad"]
            + 0.25 * parameters["motion_phase_rad"]
        )
        return balance * detuning_envelope * math.sin(angle) ** 2

    def _detection(self, excitation_probability):
        false_positive = float(self.simulation.get("detection_false_positive", 0.02))
        contrast = float(self.simulation.get("detection_contrast", 0.93))
        return min(1.0, max(0.0, false_positive + contrast * excitation_probability))

    @staticmethod
    def _load_manifest():
        path = Path(__file__).resolve().with_name("block_pipeline.json")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("invalid block_pipeline.json schema")
        return manifest

    @staticmethod
    def _validate_scan_points(raw_points):
        if not isinstance(raw_points, list) or not raw_points:
            raise ValueError("scan_points must be a non-empty list")
        if len(raw_points) > MAX_SCAN_POINTS:
            raise ValueError("scan_points exceeds the safety limit")
        keys = None
        points = []
        for index, raw_point in enumerate(raw_points):
            if not isinstance(raw_point, dict):
                raise ValueError(f"scan point {index} must be a mapping")
            if keys is None:
                keys = set(raw_point)
            elif set(raw_point) != keys:
                raise ValueError("every scan point must contain the same paths")
            point = {}
            for path, value in raw_point.items():
                if not isinstance(path, str) or not PARAMETER_PATH.fullmatch(path):
                    raise ValueError(f"invalid Block parameter path: {path!r}")
                if isinstance(value, bool):
                    raise ValueError(f"Block parameter must be numeric: {path}")
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"Block parameter must be finite: {path}")
                point[path] = numeric
            points.append({path: point[path] for path in sorted(point)})
        return points

    @staticmethod
    def _validate_bindings(block_id, raw_bindings):
        if not isinstance(raw_bindings, dict) or not raw_bindings:
            raise ValueError(f"Block {block_id} must bind at least one device")
        bindings = {}
        for role, devices in raw_bindings.items():
            if not isinstance(role, str) or not IDENTIFIER.fullmatch(role):
                raise ValueError(f"invalid binding role in Block: {block_id}")
            if not isinstance(devices, list) or not devices:
                raise ValueError(
                    f"Block binding must contain devices: {block_id}.{role}"
                )
            if any(
                not isinstance(device, str) or not DEVICE_NAME.fullmatch(device)
                for device in devices
            ):
                raise ValueError(f"invalid device binding: {block_id}.{role}")
            bindings[role] = devices
        return bindings

    @staticmethod
    def _parameter_value(path, value, definition):
        if not isinstance(definition, dict):
            raise ValueError(f"invalid parameter definition: {path}")
        if isinstance(value, bool):
            raise ValueError(f"Block parameter must be numeric: {path}")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Block parameter must be finite: {path}")
        kind = definition.get("kind")
        if kind == "integer":
            if not numeric.is_integer():
                raise ValueError(f"Block parameter must be an integer: {path}")
            normalized = int(numeric)
        elif kind == "number":
            normalized = numeric
        else:
            raise ValueError(f"invalid parameter kind: {path}")
        minimum = float(definition.get("minimum", -math.inf))
        maximum = float(definition.get("maximum", math.inf))
        if not minimum <= normalized <= maximum:
            raise ValueError(
                f"Block parameter {path}={normalized} is outside [{minimum}, {maximum}]"
            )
        return normalized

    @staticmethod
    def _identifier(value, label):
        if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
            raise ValueError(f"{label} must be an identifier")
        return value

    @staticmethod
    def _positive_integer(value, label):
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a positive integer")
        numeric = float(value)
        if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
            raise ValueError(f"{label} must be a positive integer")
        return int(numeric)

    @staticmethod
    def _canonical_json(value):
        return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)

    @staticmethod
    def _require(condition, message):
        if not condition:
            raise ValueError(message)
