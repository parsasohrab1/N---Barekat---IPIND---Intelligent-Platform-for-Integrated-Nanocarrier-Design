# Running the 100 ns real-MD campaign in the cloud (TRL criterion R3)

Goal: produce `docs/md_validation.json` with `"complete": true`, meaning **every** candidate in
`candidates.txt` ran on a real MD engine (OpenMM) for **≥ 100 ns**. The TRL assessor
(`python -m ipind2.trl`) reads exactly that flag, so a short or partial run can never count.

## One command

```bash
bash deploy/cloud_md/run.sh 100          # all 5 candidates, 100 ns each
bash deploy/cloud_md/run.sh 100 0/2      # shard: this machine runs candidates 0,2,4
bash deploy/cloud_md/run.sh 100 1/2      # shard: another machine/session runs candidates 1,3
```

It prints the hardware (GPU/CPU/RAM/disk), installs micromamba + the `ipind-md` environment on first use
(OpenMM from conda-forge — the CUDA build is chosen automatically when a driver is visible), then runs
`python -m ipind2.md_simulation.campaign`. Output goes to `md_out/` and checkpoints to `md_work/`.

**Always read the hardware block first.** If it says `NO NVIDIA GPU visible`, the run is CPU-only and slow
(see the estimate below); decide before burning hours.

## It is resumable — use that

Every 1 ns the full OpenMM state (positions, velocities, integrator) and that segment's frames are
checkpointed in `md_work/<candidate-hash>/`. If the session ends, the machine is preempted, or a command is
killed, **just run the same command again**: finished candidates are skipped and unfinished ones continue from
their last checkpoint. Asking for a larger `NS` later *extends* a finished run. A resumed run is statistically
equivalent to an uninterrupted one, not bit-identical (the integrator's random stream is not checkpointed).

Keep `md_work/` and `md_out/` somewhere that survives the session (commit small result files, copy the
work dir to storage). Foreground commands in some environments are capped (~10 min): launch with
`nohup bash deploy/cloud_md/run.sh 100 > md.log 2>&1 &` and poll `md.log`.

## How long will it take? (measure, don't trust)

Measured on the project laptop (8 CPU threads + MX450 via OpenCL), 160–220-atom lipids:
**65–144 ns/day**, i.e. 17–37 h per candidate for 100 ns. A real datacenter GPU should be faster, but small
systems do not scale linearly with GPU size, so the first `[segment N]` lines in the log (1 ns each) tell the
true speed: `100 ns` ≈ `100 / (ns per segment-hours × 24)` days. If CPU-only with few cores, expect slower than
the laptop. Use sharding across machines/sessions to parallelize (one candidate per GPU).

## Merge shards and finish

```bash
python -m ipind2.md_simulation.campaign --merge md_out/md_validation_shard0of2.json md_out/md_validation_shard1of2.json \
       --out docs/md_validation.json
python -m ipind2.trl --tests-passed yes          # R3 becomes met only if complete=true
```

`--merge` recomputes `complete` from the merged candidates (it never trusts a shard's flag), dedupes
candidates, and drops a failure that another shard later completed. Then update the "Real MD runs" section of
`docs/MODEL_VALIDATION.md` and the R3 row of `docs/TRL_ASSESSMENT.md` from the real numbers.

## What this MD is (and is not)

OpenFF 2.2.0 "Sage" + **Gasteiger** charges + **OBC2 implicit solvent**, one solute molecule, Langevin 310 K,
2 fs. It is **not** CHARMM36/OPLS-AA, not explicit water, not a self-assembled particle, and gives no binding
free energy. On Linux, AmberTools is available, so AM1-BCC charges (and, with explicit solvent, a closer match to
the SRS) are possible but **not implemented or tested here** — treat that as a deliberate upgrade, not a switch
to flip. Elements without Sage parameters (Au, Fe, Si, Zn, ...) are rejected cleanly.

## Troubleshooting

- `ImportError`/crash in `numpy.linalg` on Windows conda envs: MKL builds can fail; `environment.yml` pins
  OpenBLAS (`libblas=*=*openblas`).
- `workdir belongs to a different run`: the checkpoint dir was made for another SMILES/seed/report interval;
  use a fresh `md_work/`.
- `non-finite coordinates`: the simulation blew up; the segment is not saved. Re-run; if it repeats, report the SMILES.
