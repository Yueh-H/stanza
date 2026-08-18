"""ARTIQ scheduler and dataset integration for Stanza routines.

ARTIQ is an experiment scheduler rather than a voltage/current instrument, so
this adapter is a named Stanza resource instead of an ``Instrument``.  Pass it
to ``RoutineRunner(resources=[backend])`` and access it as
``ctx.resources.artiq`` from a routine.

Only experiment aliases declared in :class:`ARTIQConfig` can be submitted.  A
routine may supply arguments, but it cannot choose an arbitrary file or class
on the ARTIQ master.
"""

from __future__ import annotations

import importlib
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ARTIQ_CONTROL_PORT = 3251
ARTIQ_SCHEDULE_TARGET = "schedule"
ARTIQ_DATASET_TARGET = "dataset_db"

RpcClientFactory = Callable[[str, int, str, float], Any]
_Clock = Callable[[], float]
_Sleeper = Callable[[float], None]
_MISSING = object()
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DATASET_PATH = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class ARTIQBackendError(RuntimeError):
    """Base error for the ARTIQ integration."""


class ARTIQResultError(ARTIQBackendError):
    """Raised when an ARTIQ result violates the requested result contract."""


class ARTIQTimeoutError(ARTIQBackendError):
    """Raised when an ARTIQ experiment does not publish completion in time."""


class ARTIQExperimentConfig(BaseModel):
    """Allowlisted ARTIQ repository experiment."""

    model_config = ConfigDict(extra="forbid")

    file: str
    class_name: str
    allowed_targets: list[str] = Field(default_factory=list)
    allowed_processes: list[str] = Field(default_factory=list)
    log_level: int = Field(default=20, ge=0)
    log_to_master: bool = True

    @field_validator("file")
    @classmethod
    def validate_repository_file(cls, value: str) -> str:
        normalized = value.strip()
        path = PurePosixPath(normalized)
        if (
            not normalized
            or "\\" in normalized
            or path.is_absolute()
            or ".." in path.parts
            or path.suffix != ".py"
        ):
            raise ValueError(
                "ARTIQ experiment file must be a relative POSIX .py path "
                "without parent traversal"
            )
        return path.as_posix()

    @field_validator("class_name")
    @classmethod
    def validate_class_name(cls, value: str) -> str:
        if not _IDENTIFIER.fullmatch(value):
            raise ValueError("ARTIQ class_name must be a Python identifier")
        return value

    @field_validator("allowed_targets")
    @classmethod
    def validate_allowed_targets(cls, value: list[str]) -> list[str]:
        targets = [target.strip() for target in value]
        if any(not target for target in targets):
            raise ValueError("allowed_targets cannot contain empty values")
        if len(set(targets)) != len(targets):
            raise ValueError("allowed_targets cannot contain duplicates")
        return targets

    @field_validator("allowed_processes")
    @classmethod
    def validate_allowed_processes(cls, value: list[str]) -> list[str]:
        processes = [process.strip() for process in value]
        if any(not _IDENTIFIER.fullmatch(process) for process in processes):
            raise ValueError("allowed_processes must contain Python identifiers")
        if len(set(processes)) != len(processes):
            raise ValueError("allowed_processes cannot contain duplicates")
        return processes


class ARTIQConfig(BaseModel):
    """Connection and experiment allowlist for an ARTIQ master."""

    model_config = ConfigDict(extra="forbid")

    name: str = "artiq"
    host: str = "127.0.0.1"
    port: int = Field(default=ARTIQ_CONTROL_PORT, ge=1, le=65535)
    pipeline: str = "main"
    priority: int = 0
    rpc_timeout_s: float = Field(default=5.0, gt=0)
    run_timeout_s: float = Field(default=120.0, gt=0)
    poll_interval_s: float = Field(default=0.1, gt=0)
    experiments: dict[str, ARTIQExperimentConfig] = Field(min_length=1)

    @field_validator("name", "host", "pipeline")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("value cannot be empty")
        return normalized

    @model_validator(mode="after")
    def validate_experiment_aliases(self) -> ARTIQConfig:
        invalid = [name for name in self.experiments if not _IDENTIFIER.fullmatch(name)]
        if invalid:
            raise ValueError(
                "ARTIQ experiment aliases must be Python identifiers: "
                + ", ".join(sorted(invalid))
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ARTIQConfig:
        """Load and validate an ARTIQ integration configuration."""
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Failed to load ARTIQ config: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("ARTIQ config root must be a mapping")
        return cls.model_validate(raw)


@dataclass(frozen=True)
class ARTIQRunResult:
    """RID-bound values returned by one ARTIQ experiment."""

    rid: int
    result_dataset_prefix: str
    values: dict[str, Any]


class ARTIQBackend:
    """Named Stanza resource backed by ARTIQ schedule and dataset RPCs."""

    def __init__(
        self,
        config: ARTIQConfig,
        *,
        rpc_client_factory: RpcClientFactory | None = None,
        clock: _Clock = time.monotonic,
        sleeper: _Sleeper = time.sleep,
    ) -> None:
        self.config = config
        self.name = config.name
        self._client_factory = rpc_client_factory or _default_rpc_client
        self._clock = clock
        self._sleep = sleeper

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        rpc_client_factory: RpcClientFactory | None = None,
    ) -> ARTIQBackend:
        """Build an ARTIQ backend from a YAML file."""
        return cls(ARTIQConfig.from_yaml(path), rpc_client_factory=rpc_client_factory)

    def experiment_config(self, alias: str) -> ARTIQExperimentConfig:
        """Return an allowlisted experiment or fail before opening an RPC."""
        try:
            return self.config.experiments[alias]
        except KeyError as exc:
            available = ", ".join(sorted(self.config.experiments))
            raise ValueError(
                f"ARTIQ experiment '{alias}' is not allowlisted. Available: {available}"
            ) from exc

    def validate_target(self, experiment_alias: str, target: str) -> None:
        """Validate a logical qubit/ion target against the experiment allowlist."""
        experiment = self.experiment_config(experiment_alias)
        if experiment.allowed_targets and target not in experiment.allowed_targets:
            allowed = ", ".join(experiment.allowed_targets)
            raise ValueError(
                f"Target '{target}' is not allowed for ARTIQ experiment "
                f"'{experiment_alias}'. Allowed: {allowed}"
            )

    def validate_process(self, experiment_alias: str, process: str) -> None:
        """Require an explicitly allowlisted process for a scan experiment."""
        experiment = self.experiment_config(experiment_alias)
        if not experiment.allowed_processes:
            raise ValueError(
                f"ARTIQ experiment '{experiment_alias}' does not allow remote "
                "process selection"
            )
        if process not in experiment.allowed_processes:
            allowed = ", ".join(experiment.allowed_processes)
            raise ValueError(
                f"Process '{process}' is not allowed for ARTIQ experiment "
                f"'{experiment_alias}'. Allowed: {allowed}"
            )

    def run_experiment(
        self,
        experiment_alias: str,
        arguments: Mapping[str, Any],
        *,
        result_dataset_prefix: str,
        result_fields: Mapping[str, str],
        done_suffix: str = "done",
        rid_suffix: str = "rid",
        timeout_s: float | None = None,
    ) -> ARTIQRunResult:
        """Submit an allowlisted experiment and collect its RID-bound datasets.

        The experiment must publish ``{prefix}.{rid_suffix}`` with its own RID
        before setting ``{prefix}.{done_suffix}`` truthy.  A unique prefix per
        submission prevents data from an older run satisfying this contract.
        """
        experiment = self.experiment_config(experiment_alias)
        prefix = _validate_dataset_path(result_dataset_prefix, "result prefix")
        done_key = _join_dataset_key(prefix, done_suffix)
        rid_key = _join_dataset_key(prefix, rid_suffix)
        field_keys = {
            name: _join_dataset_key(prefix, suffix)
            for name, suffix in result_fields.items()
        }
        effective_timeout = (
            self.config.run_timeout_s if timeout_s is None else float(timeout_s)
        )
        if effective_timeout <= 0:
            raise ValueError("timeout_s must be positive")

        schedule = self._open_client(ARTIQ_SCHEDULE_TARGET)
        datasets: Any | None = None
        rid: int | None = None
        try:
            datasets = self._open_client(ARTIQ_DATASET_TARGET)
            expid = {
                "file": experiment.file,
                "class_name": experiment.class_name,
                "arguments": dict(arguments),
                "log_level": experiment.log_level,
                "log_to_master": experiment.log_to_master,
            }
            rid = int(
                schedule.submit(
                    self.config.pipeline,
                    expid,
                    priority=self.config.priority,
                    due_date=None,
                    flush=False,
                )
            )
            deadline = self._clock() + effective_timeout

            while self._clock() < deadline:
                done = _try_get_dataset(datasets, done_key)
                if done is not _MISSING and _as_completion_flag(done, done_key):
                    result_rid = int(_required_dataset(datasets, rid_key))
                    if result_rid != rid:
                        raise ARTIQResultError(
                            f"ARTIQ result identity mismatch: submitted RID={rid}, "
                            f"dataset RID={result_rid}"
                        )
                    values = {
                        name: _required_dataset(datasets, key)
                        for name, key in field_keys.items()
                    }
                    return ARTIQRunResult(
                        rid=rid,
                        result_dataset_prefix=prefix,
                        values=values,
                    )
                self._sleep(self.config.poll_interval_s)

            _request_termination(schedule, rid)
            raise ARTIQTimeoutError(
                f"ARTIQ RID={rid} did not publish '{done_key}' within "
                f"{effective_timeout:g}s"
            )
        finally:
            _close_rpc(datasets)
            _close_rpc(schedule)

    def get_dataset(self, key: str) -> Any:
        """Read one required dataset from the ARTIQ master."""
        validated_key = _validate_dataset_path(key, "dataset key")
        client = self._open_client(ARTIQ_DATASET_TARGET)
        try:
            return _required_dataset(client, validated_key)
        finally:
            _close_rpc(client)

    def set_datasets(self, values: Mapping[str, Any], *, persist: bool = True) -> None:
        """Publish calibration values, persistently by default, to ARTIQ."""
        validated = {
            _validate_dataset_path(key, "dataset key"): value
            for key, value in values.items()
        }
        client = self._open_client(ARTIQ_DATASET_TARGET)
        try:
            for key, value in validated.items():
                client.set(key, value, persist=persist)
        finally:
            _close_rpc(client)

    def _open_client(self, target: str) -> Any:
        return self._client_factory(
            self.config.host,
            self.config.port,
            target,
            self.config.rpc_timeout_s,
        )


def _default_rpc_client(host: str, port: int, target: str, timeout_s: float) -> Any:
    try:
        pc_rpc = importlib.import_module("sipyco.pc_rpc")
    except ImportError as exc:
        raise ARTIQBackendError(
            "ARTIQ integration requires sipyco from an ARTIQ environment. "
            "Run Stanza in the same Python/Nix environment as artiq_master."
        ) from exc
    return pc_rpc.Client(host, port, target, timeout=timeout_s)


def _validate_dataset_path(value: str, label: str) -> str:
    normalized = value.strip().strip(".")
    if not normalized or not _DATASET_PATH.fullmatch(normalized):
        raise ValueError(f"Invalid ARTIQ {label}: {value!r}")
    return normalized


def _join_dataset_key(prefix: str, suffix: str) -> str:
    return f"{prefix}.{_validate_dataset_path(suffix, 'dataset suffix')}"


def _try_get_dataset(client: Any, key: str) -> Any:
    try:
        return client.get(key)
    except KeyError:
        return _MISSING


def _required_dataset(client: Any, key: str) -> Any:
    value = _try_get_dataset(client, key)
    if value is _MISSING:
        raise ARTIQResultError(f"ARTIQ result dataset is missing: {key}")
    return value


def _as_completion_flag(value: Any, key: str) -> bool:
    if isinstance(value, (list, tuple, dict, set)):
        raise ARTIQResultError(f"ARTIQ completion dataset must be scalar: {key}")
    try:
        return bool(value)
    except (TypeError, ValueError) as exc:
        raise ARTIQResultError(
            f"ARTIQ completion dataset cannot be interpreted as bool: {key}"
        ) from exc


def _request_termination(schedule: Any, rid: int) -> None:
    try:
        schedule.request_termination(rid)
    except Exception:
        # Preserve the timeout as the primary failure; the master may already
        # have removed a failed/finished RID from the schedule.
        pass


def _close_rpc(client: Any) -> None:
    close = getattr(client, "close_rpc", None)
    if callable(close):
        close()


__all__ = [
    "ARTIQBackend",
    "ARTIQBackendError",
    "ARTIQConfig",
    "ARTIQExperimentConfig",
    "ARTIQResultError",
    "ARTIQRunResult",
    "ARTIQTimeoutError",
    "RpcClientFactory",
]
