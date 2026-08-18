# ARTIQ trapped-ion Rabi and parameter scans

This example connects Stanza scan and calibration routines to an ARTIQ master through
its standard SiPyCo `schedule` and `dataset_db` RPC targets.

```text
Stanza routine
  -> allowlisted experiment alias + scan_config_json
  -> ARTIQ scheduler (RID)
  -> lab-owned allowlisted process
  -> RID-bound count datasets
  -> Stanza contract validation
  -> optional Rabi fit and calibration datasets
```

## What is real in this example

The scheduler submission, RID binding, polling, dataset reads, scan validation,
Rabi fit, and calibration publication use the production-shaped interfaces.
The supplied `artiq_repository/stanza_rabi_calibration.py` and
`artiq_repository/stanza_parameter_scan.py` generate deterministic traces on
the ARTIQ host and **do not drive lasers, DDS channels, PMTs, or ions**. They
are contract simulators, not hardware claims.

For a real device, keep the Stanza code unchanged and point the experiment
aliases in `artiq.yaml` at laboratory-owned `EnvExperiment` classes that
implement the same contracts.

## Run the contract simulator

1. From this example directory, start a temporary no-hardware master:

   ```bash
   cd examples/artiq_trapped_ion
   artiq_master \
     --device-db device_db.py \
     --dataset-db /tmp/stanza-artiq-datasets.mdb \
     --repository artiq_repository
   ```

2. Confirm its control RPC is reachable at the host and port in `artiq.yaml`.
3. From the Stanza repository root, use an environment that contains SiPyCo
   (normally the same ARTIQ/Nix environment as the master).
4. Execute:

   ```bash
   python examples/artiq_trapped_ion/run_rabi.py
   python examples/artiq_trapped_ion/run_parameter_scan.py
   ```

The example is safe to run without hardware because the reference experiment
has no `core` or physical device binding.

The allowlisted `file` in `artiq.yaml` is resolved relative to the
`artiq_master` working directory. In a laboratory deployment, change it to the
fixed path of the lab-owned experiment while keeping it relative and
allowlisted.

## Generic amp/frequency/time/phase scan

`trapped_ion_parameter_scan` accepts four canonical pulse controls:

| Parameter | Unit and validation |
|---|---|
| `amplitude` | Normalized amplitude in `[0, 1]` |
| `frequency_hz` | Frequency in Hz, greater than zero |
| `duration_s` | Pulse/process duration in seconds, zero or greater |
| `phase_rad` | Finite phase in radians |

Put any subset in `scan_axes` and supply the rest in `fixed_parameters`.
Every generated point always contains all four values.

```python
result = runner.run(
    "trapped_ion_parameter_scan",
    target_ion="ion_0",
    process="demo_pulse_response",
    scan_mode="cartesian",
    scan_axes={
        "amplitude": [0.25, 0.75],
        "frequency_hz": [99.95e6, 100e6, 100.05e6],
        "duration_s": [2e-6, 6e-6, 10e-6],
        "phase_rad": [0.0, 1.5707963267948966],
    },
    fixed_parameters={},
    shots_per_point=100,
)
```

`scan_mode="cartesian"` generates every combination. `scan_mode="zip"`
walks equally sized axes in lock-step, which also supports an arbitrary list
of correlated control points. A request is limited to 10,000 expanded points.

The `process` value is not Python source. It must appear in
`allowed_processes` for the selected experiment in `artiq.yaml`, and the ARTIQ
experiment must map that name to a fixed handler. A laboratory implementation
can map each point into a kernel such as:

```python
run_point(
    amplitude=point["amplitude"],
    frequency_hz=point["frequency_hz"],
    duration_s=point["duration_s"],
    phase_rad=point["phase_rad"],
)
```

The laboratory handler must still enforce device-specific frequency, duration,
power, and interlock limits before entering a kernel. `phase_rad` is the wire
unit; convert it to turns inside the handler when the selected DDS API expects
turns.

The generic experiment returns `process`, `target_ion`, `scan_points_json`,
`signal_counts`, `shots_per_point`, and `shots_completed` beneath the RID-bound
result prefix. Stanza rejects a changed process or target, changed point
coordinates, incomplete shots, or invalid counts.

## Rabi input contract

Stanza submits one string argument named `scan_config_json`:

```json
{
  "schema_version": 1,
  "routine": "trapped_ion_rabi_calibration",
  "target_ion": "ion_0",
  "pulse_durations_s": [0.0, 0.000001],
  "shots_per_point": 100,
  "result_dataset_prefix": "stanza.trapped_ion.rabi.ion_0.<nonce>",
  "experiment_options": {}
}
```

The file and class are never supplied by the routine caller. They come from
the local `artiq.yaml` allowlist, so a remote Control request cannot select an
arbitrary Python program on the master.

## Rabi result contract

The ARTIQ experiment publishes the following datasets below the unique result
prefix:

| Suffix | Meaning |
|---|---|
| `rid` | ARTIQ scheduler RID; must equal the submitted RID |
| `pulse_durations_s` | Actual scan axis |
| `excited_counts` | Excited-state shots at each scan point |
| `shots_per_point` | Shots used at each point |
| `shots_completed` | Total completed shots |
| `status` | Must be `success` before fitting |
| `done` | Written truthy only after all other result datasets |

Stanza rejects mismatched RIDs, changed scan axes, partial shot counts,
non-integral counts, out-of-range probabilities, failed status, low fit quality,
or a fitted pi time outside the scan window.

When `publish_calibration=True`, an accepted fit is persisted under:

```text
calibration.trapped_ion.<target>.rabi.*
```

An unaccepted fit publishes `ready=false` and diagnostics but does not replace
the last accepted pi-time datasets.
