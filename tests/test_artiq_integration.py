from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from stanza.integrations.artiq import (
    ARTIQBackend,
    ARTIQConfig,
    ARTIQResultError,
    ARTIQTimeoutError,
)


class FakeDatasetClient:
    def __init__(self, values: dict[str, Any]):
        self.values = values
        self.set_calls: list[tuple[str, Any, bool | None]] = []
        self.closed = False

    def get(self, key: str) -> Any:
        if key not in self.values:
            raise KeyError(key)
        return self.values[key]

    def set(self, key: str, value: Any, persist: bool | None = None) -> None:
        self.values[key] = value
        self.set_calls.append((key, value, persist))

    def close_rpc(self) -> None:
        self.closed = True


class FakeScheduleClient:
    def __init__(self, rid: int = 42):
        self.rid = rid
        self.submissions: list[tuple[Any, ...]] = []
        self.termination_requests: list[int] = []
        self.closed = False

    def submit(self, *args: Any, **kwargs: Any) -> int:
        self.submissions.append((*args, kwargs))
        return self.rid

    def request_termination(self, rid: int) -> None:
        self.termination_requests.append(rid)

    def close_rpc(self) -> None:
        self.closed = True


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


def make_config(**overrides: Any) -> ARTIQConfig:
    values = {
        "host": "artiq.test",
        "poll_interval_s": 0.1,
        "run_timeout_s": 1.0,
        "experiments": {
            "rabi": {
                "file": "calibrations/rabi.py",
                "class_name": "RabiCalibration",
                "allowed_targets": ["ion_0"],
            }
        },
    }
    values.update(overrides)
    return ARTIQConfig.model_validate(values)


def make_backend(
    datasets: dict[str, Any],
    *,
    rid: int = 42,
    fake_time: FakeTime | None = None,
) -> tuple[ARTIQBackend, FakeScheduleClient, list[FakeDatasetClient]]:
    schedule = FakeScheduleClient(rid)
    dataset_clients: list[FakeDatasetClient] = []

    def factory(host: str, port: int, target: str, timeout_s: float) -> Any:
        assert (host, port, timeout_s) == ("artiq.test", 3251, 5.0)
        if target == "schedule":
            return schedule
        client = FakeDatasetClient(datasets)
        dataset_clients.append(client)
        return client

    clock = fake_time or FakeTime()
    backend = ARTIQBackend(
        make_config(),
        rpc_client_factory=factory,
        clock=clock,
        sleeper=clock.sleep,
    )
    return backend, schedule, dataset_clients


def test_run_experiment_submits_allowlisted_expid_and_reads_bound_result():
    prefix = "stanza.rabi.ion_0.run1"
    datasets = {
        f"{prefix}.done": True,
        f"{prefix}.rid": 42,
        f"{prefix}.status": "success",
        f"{prefix}.counts": [1, 2, 3],
    }
    backend, schedule, dataset_clients = make_backend(datasets)

    result = backend.run_experiment(
        "rabi",
        {"scan_config_json": "{}"},
        result_dataset_prefix=prefix,
        result_fields={"status": "status", "counts": "counts"},
    )

    assert result.rid == 42
    assert result.values == {"status": "success", "counts": [1, 2, 3]}
    pipeline, expid, submit_options = schedule.submissions[0]
    assert pipeline == "main"
    assert expid == {
        "file": "calibrations/rabi.py",
        "class_name": "RabiCalibration",
        "arguments": {"scan_config_json": "{}"},
        "log_level": 20,
        "log_to_master": True,
    }
    assert submit_options == {
        "priority": 0,
        "due_date": None,
        "flush": False,
    }
    assert schedule.closed
    assert dataset_clients[0].closed


def test_run_experiment_rejects_result_from_another_rid():
    prefix = "stanza.rabi.ion_0.run2"
    backend, _, _ = make_backend({f"{prefix}.done": True, f"{prefix}.rid": 99})

    with pytest.raises(ARTIQResultError, match="identity mismatch"):
        backend.run_experiment(
            "rabi",
            {},
            result_dataset_prefix=prefix,
            result_fields={},
        )


def test_run_experiment_times_out_and_requests_termination():
    fake_time = FakeTime()
    backend, schedule, _ = make_backend({}, fake_time=fake_time)

    with pytest.raises(ARTIQTimeoutError, match="did not publish"):
        backend.run_experiment(
            "rabi",
            {},
            result_dataset_prefix="stanza.rabi.ion_0.timeout",
            result_fields={},
            timeout_s=0.25,
        )

    assert schedule.termination_requests == [42]


def test_dataset_connection_failure_still_closes_schedule_client():
    schedule = FakeScheduleClient()

    def factory(host: str, port: int, target: str, timeout_s: float) -> Any:
        if target == "schedule":
            return schedule
        raise ConnectionError("dataset DB unavailable")

    backend = ARTIQBackend(make_config(), rpc_client_factory=factory)

    with pytest.raises(ConnectionError, match="dataset DB unavailable"):
        backend.run_experiment(
            "rabi",
            {},
            result_dataset_prefix="stanza.rabi.ion_0.connection_failure",
            result_fields={},
        )

    assert schedule.closed


def test_backend_rejects_unknown_experiment_and_target_before_rpc():
    backend, schedule, _ = make_backend({})

    with pytest.raises(ValueError, match="not allowlisted"):
        backend.experiment_config("spectroscopy")
    with pytest.raises(ValueError, match="not allowed"):
        backend.validate_target("rabi", "ion_9")
    with pytest.raises(ValueError, match="does not allow remote process"):
        backend.validate_process("rabi", "carrier")
    assert schedule.submissions == []


def test_set_datasets_validates_and_publishes_values():
    datasets: dict[str, Any] = {}
    backend, _, dataset_clients = make_backend(datasets)

    backend.set_datasets({"calibration.ion_0.rabi.ready": True})

    assert datasets == {"calibration.ion_0.rabi.ready": True}
    assert dataset_clients[0].set_calls == [
        ("calibration.ion_0.rabi.ready", True, True)
    ]
    assert dataset_clients[0].closed


def test_config_rejects_unsafe_repository_path():
    with pytest.raises(ValidationError, match="relative POSIX"):
        make_config(
            experiments={
                "rabi": {
                    "file": "../outside.py",
                    "class_name": "RabiCalibration",
                }
            }
        )


def test_example_yaml_loads_as_an_allowlisted_artiq_config():
    repo_root = Path(__file__).resolve().parents[1]

    config = ARTIQConfig.from_yaml(
        repo_root / "examples" / "artiq_trapped_ion" / "artiq.yaml"
    )

    assert config.host == "127.0.0.1"
    assert (
        config.experiments["rabi"].file == "artiq_repository/stanza_rabi_calibration.py"
    )
    assert config.experiments["rabi"].class_name == "StanzaRabiCalibration"
    assert config.experiments["rabi"].allowed_targets == ["ion_0", "ion_1"]
    parameter_scan = config.experiments["parameter_scan"]
    assert parameter_scan.file == "artiq_repository/stanza_parameter_scan.py"
    assert parameter_scan.class_name == "StanzaParameterScan"
    assert parameter_scan.allowed_processes == ["demo_pulse_response"]
    block_pipeline = config.experiments["block_pipeline"]
    assert block_pipeline.file == "artiq_repository/stanza_block_pipeline.py"
    assert block_pipeline.class_name == "StanzaBlockPipeline"
    assert block_pipeline.allowed_targets == ["ion_0", "ion_1"]
    assert block_pipeline.allowed_processes == ["single_qubit_scan", "ms_gate_scan"]
