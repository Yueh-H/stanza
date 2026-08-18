# ARTIQ trapped-ion Rabi calibration

This example connects a Stanza calibration routine to an ARTIQ master through
its standard SiPyCo `schedule` and `dataset_db` RPC targets.

```text
Stanza routine
  -> allowlisted experiment alias + scan_config_json
  -> ARTIQ scheduler (RID)
  -> lab-owned Rabi experiment
  -> RID-bound count datasets
  -> Stanza fit and acceptance gate
  -> optional calibration datasets
```

## What is real in this example

The scheduler submission, RID binding, polling, dataset reads, Rabi fit, and
calibration publication use the production-shaped interfaces. The supplied
`artiq_repository/stanza_rabi_calibration.py` generates a deterministic trace
on the ARTIQ host and **does not drive lasers, DDS channels, PMTs, or ions**.
It is a contract simulator, not a hardware claim.

For a real device, keep the Stanza code unchanged and point the `rabi` alias in
`artiq.yaml` at a laboratory-owned `EnvExperiment` that implements the same
contract.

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
   ```

The example is safe to run without hardware because the reference experiment
has no `core` or physical device binding.

The allowlisted `file` in `artiq.yaml` is resolved relative to the
`artiq_master` working directory. In a laboratory deployment, change it to the
fixed path of the lab-owned experiment while keeping it relative and
allowlisted.

## Input contract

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

## Result contract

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
