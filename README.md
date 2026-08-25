# Corrected LLM-NIDS Experiments

Code and compact JSON artifacts for the corrected Phase 7 and Phase 8 network
intrusion detection experiments. The study compares five local classifiers,
OpenAI GPT-5.6 Sol, and Claude Sonnet 5 on capture-held-out MCFP traffic.

This repository contains no packet captures, SQLite databases, prediction-level
outputs, provider journals, prompt transcripts, or API credentials. The prompt
templates required to reproduce the experiments are included in the source.

## Experiment matrix

| Study | Input | Local models | Hosted contexts | API repeats | Decisions/provider |
|---|---|---|---|---:|---:|
| Phase 7 local | Full local grid: minimal, Mercury, combined, windows, and ablation | RF, XGBoost, LightGBM, CART, KNN | — | — | — |
| Phase 7 minimal | Ordered minimal session summaries | Same local artifact | No memory and 8-example memory | 5 | 10,000 |
| Phase 7 Mercury | Ordered Mercury session summaries | Same local artifact | No memory and 8-example memory | 3 | 6,000 |
| Phase 8 | Up to 5, 10, 20, or 50 minimal per-packet feature rows | RF only | No memory | 3 | 2,400 |

Phase 8 measures sensitivity to the maximum number of extracted record rows. It
is not an online time-to-alert experiment. API repeats reuse the same sessions
and measure output variation; they are not independent test samples.

## Data and labels

The corrected suite uses five public CTU Malware Capture Facility Project
(MCFP) captures. A reproducible infected-host/time policy supplies proxy labels.
Boundary-crossing, right-censored, capped, and predeclared cross-capture replay
records are excluded from the primary cohort. See [docs/DATA.md](docs/DATA.md).

## Install

Python 3.11 is required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rerun.lock
python -m pip check
python -m pytest -q
```

`requirements-rerun.lock` pins direct dependencies used for the corrected run;
it is not a hash-locked transitive environment file.

## Run the studies

Run data acquisition and the support gate first, then use the study-specific
guides:

- [Data acquisition and provenance](docs/DATA.md)
- [Phase 7 local classifiers](docs/PHASE7_LOCAL.md)
- [Phase 7 minimal GPT/Sonnet](docs/PHASE7_MINIMAL.md)
- [Phase 7 Mercury GPT/Sonnet](docs/PHASE7_MERCURY.md)
- [Phase 8 prefix study](docs/PHASE8.md)

Every paid command has a matching `--dry-run` preflight. The full hosted suite
contains 36,800 logical decisions. Verify provider access, quotas, and current
pricing before removing `--dry-run`.

## Repository layout

- `src/`: extraction, splitting, prompting, local models, and hosted-model code.
- `configs/`: pinned capture metadata and experiment profiles.
- `scripts/`: support, provider, pairing, and Phase 8 validators.
- `tests/`: no-network protocol and recovery tests.
- `results/published/corrected_20260825/`: aggregate JSON artifacts and normalized metrics.

The published JSON artifacts are compact derivatives. Their source hashes
identify the private prediction-level evidence, which is intentionally not
committed. HTML and LaTeX reports are excluded.

## Safety and reproducibility

- API keys are read only from environment variables.
- Provider SDK retries are disabled; retry and interruption histories are
  recorded by the experiment runner.
- Phase 8 and the three-repeat Mercury profile use write-ahead attempt journals
  locally. Journals must never be committed.
- Resume only with the same run ID, code, database fingerprint, model, prompt,
  profile, and provider controls.
- Raw traffic and labels remain subject to the upstream MCFP terms.

See [SECURITY.md](SECURITY.md) before reporting a vulnerability or accidental
credential exposure.

## Scope

Results use policy-proxy labels and five held-out captures from one laboratory
corpus. They do not establish forensic flow truth, cross-network
generalization, or deployment false-alert rates.

No license has been selected. Copyright remains with the repository owner.
