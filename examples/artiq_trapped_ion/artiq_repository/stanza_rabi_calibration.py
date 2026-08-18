"""ARTIQ contract simulator for the Stanza trapped-ion Rabi example.

This experiment proves scheduler, argument, RID, and dataset integration.  It
does not drive physical hardware.  A laboratory experiment can replace this
file while keeping the same input/output contract documented next to the
example.
"""

import json

import numpy as np
from artiq.experiment import EnvExperiment, StringValue


class StanzaRabiCalibration(EnvExperiment):
    """Produce a deterministic Rabi trace through the real ARTIQ master."""

    def build(self):
        self.setattr_device("scheduler")
        self.setattr_argument("scan_config_json", StringValue("{}"))

    def prepare(self):
        config = json.loads(self.scan_config_json)
        if config.get("schema_version") != 1:
            raise ValueError("unsupported scan_config_json schema_version")
        if config.get("routine") != "trapped_ion_rabi_calibration":
            raise ValueError("unexpected calibration routine")

        self.target_ion = str(config["target_ion"])
        self.pulse_durations_s = np.asarray(config["pulse_durations_s"], dtype=float)
        self.shots_per_point = int(config["shots_per_point"])
        self.result_dataset_prefix = str(config["result_dataset_prefix"])
        self.options = dict(config.get("experiment_options") or {})
        if self.pulse_durations_s.ndim != 1 or self.pulse_durations_s.size < 8:
            raise ValueError("pulse_durations_s must contain at least 8 points")
        if self.shots_per_point <= 0:
            raise ValueError("shots_per_point must be positive")

    def run(self):
        prefix = self.result_dataset_prefix
        self.set_dataset(f"{prefix}.done", False, broadcast=True, archive=False)
        self.set_dataset(
            f"{prefix}.rid", int(self.scheduler.rid), broadcast=True, archive=False
        )
        status = "failed"
        try:
            pi_time_s = float(self.options.get("simulation_pi_time_s", 12.5e-6))
            contrast = float(self.options.get("simulation_contrast", 0.9))
            offset = float(self.options.get("simulation_offset", 0.05))
            if pi_time_s <= 0.0:
                raise ValueError("simulation_pi_time_s must be positive")
            probabilities = (
                offset
                + contrast
                * np.sin(np.pi * self.pulse_durations_s / (2.0 * pi_time_s)) ** 2
            )
            if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
                raise ValueError("simulated probabilities leave [0, 1]")
            excited_counts = np.rint(probabilities * self.shots_per_point).astype(
                np.int32
            )

            self.set_dataset(
                f"{prefix}.pulse_durations_s",
                self.pulse_durations_s,
                broadcast=True,
                archive=False,
            )
            self.set_dataset(
                f"{prefix}.excited_counts",
                excited_counts,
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
                int(self.shots_per_point * self.pulse_durations_s.size),
                broadcast=True,
                archive=False,
            )
            status = "success"
        finally:
            self.set_dataset(f"{prefix}.status", status, broadcast=True, archive=False)
            self.set_dataset(f"{prefix}.done", True, broadcast=True, archive=False)
