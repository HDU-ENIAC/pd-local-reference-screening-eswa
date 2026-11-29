# Local-reference neural screening of PD candidates

Companion implementation and frozen-result release for manuscript v185,
**A Local-Reference Neural Network for Candidate Screening in Partial Discharge Monitoring**.

The main scorer is trained using 75% measured PD segments and 25% simulated PD
pulses among event-containing training windows. The main operating point uses
128 normal calibration windows, alpha 0.05, eight references and three seeds.
The downstream CNN uses the mixed-trained main-comparison checkpoints. The
fixed downstream MantisV2 detector retains its simulated-PD-trained checkpoints.

## Files and data

- This repository: model implementation, training/inference entry points,
  three main checkpoints, initial states, frozen scores, result reproduction,
  tests and lightweight manifests.
- `04_pd_screening_data_v2.zip`: prepared training, validation and evaluation
  windows, control datasets, 94 measured PD segments and source/split metadata.
- `05_pd_screening_models_v2.zip`: all 33 retained neural checkpoints, including
  baselines, ablations, training-source controls and the fixed MantisV2 backend.

The two archives are distributed separately from GitHub. Extract the downloaded
archives beside this repository:

```text
workspace/
  pd-local-reference-screening-eswa/
    README.md
    train.py
    checkpoints/
  pd_screening_data_v2/
    training/
    evaluation/
  pd_screening_models_v2/
    proposed/
    pd_cnn/
    legacy_mantis/
```

The manuscript repository URL is
https://github.com/HDU-ENIAC/pd-local-reference-screening-eswa.
Data and model weights are published at https://doi.org/10.5281/zenodo.24648747.
Direct archive downloads are listed in [DATA_ACCESS.md](DATA_ACCESS.md).
The earlier dataset DOI `10.5281/zenodo.24540220` identifies the simulation-based
v1 archive, not these updated mixed-training inputs.

## Quick start

Use Python 3.11 and a clean environment. Install a PyTorch build suitable for
your CPU/CUDA hardware, then install the remaining requirements.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce_results.py --output outputs/reproduced
python validate_data.py --data ../pd_screening_data_v2
python rebuild_pd_templates.py --data ../pd_screening_data_v2 --output outputs/rebuilt_templates
```

`reproduce_results.py` uses the bundled per-window query and calibration scores.
It recomputes all four main tables, both calibration scans, reference replacement,
timing offsets, and conditional paired intervals. It checks 75 table cells against
the current manuscript and compares numerical outputs with archived summaries.
It runs on CPU and performs no model fitting or score generation.

## Frozen-model inference

```bash
python evaluate_dataset.py --data ../pd_screening_data_v2/evaluation/measured/main --method proposed --seed 611013 --check-archived --output outputs/fresh_main
python evaluate_dataset.py --data ../pd_screening_data_v2/evaluation/measured/design --method proposed --seed 611013 --check-archived --output outputs/fresh_design
```

Use `--device cuda` for GPU inference; CPU is the default. `--limit 1` is a
smoke test only. The archive score comparison uses a maximum absolute tolerance
of 0.0003, not a promise of bit-identical scores on different hardware.

For additional neural methods, install `requirements-baselines.txt`, download
the model archive, and select `--method pd_cnn`, `bilstm`, `modern`,
`mantis_query` or `legacy_mantis`. The `mantis_query` checkpoint is the mixed
main-comparison baseline; `legacy_mantis` is the fixed simulated-trained backend.
ModernTCN's three required source files and upstream MIT notice are included.
Mantis is installed as `mantis-tsfm`; no upstream pretrained download is needed
when loading the provided full adapted checkpoint.

QUANT is included in frozen-score result reproduction. Its GPL implementation
and fitted classifier are not redistributed in this repository. Obtain its
implementation from https://github.com/angus924/quant for independent retraining.
Baseline optimization drivers are not provided as a complete retraining pipeline;
their settings and checkpoint selection are documented in `BASELINE_TRAINING.md`.

Optional baseline versions were used with PyTorch 2.3.1 and torchvision 0.18.1;
use the matching optional requirements in a separate environment rather than
mixing an incompatible PyTorch/torchvision pair into an existing installation.

## Proposed-model training

```bash
python train.py --data ../pd_screening_data_v2/training/mixed75/train.npz --seed 611013 --device cuda --output outputs/train_611013
python train.py --data ../pd_screening_data_v2/training/mixed75/train.npz --variant global --seed 611013 --device cuda --output outputs/global_611013
python prepare_mixed_training.py --data ../pd_screening_data_v2 --output outputs/rebuilt_mixed75
```

Repeat training for seeds 611014 and 611015. For the training-source controls,
use `training/synthetic/train.npz` or `training/measured/train.npz` with the same
schedule. All local variants use fixed initial states, 4200 optimizer updates,
effective batch size 64 with microbatches of four, AdamW, an optimizer reset at
step 3600 and frozen batch-normalization running statistics. The final checkpoint
is retained. `--steps` below 4200 is only for debugging, not paper reproduction.

## Input and evaluation contract

Inputs are 512-sample windows at 40 MS/s, with approximately aligned normal
excitation responses. The reference-only edge standard deviation scales all
windows. A 64-sample Hann STFT with hop four produces a 32-by-128 log-power map.
The shared encoder and temporal scoring head compare the candidate with normal
reference features; the maximum logit at samples 32 through 447 is the score.

Normal calibration scores determine the order-statistic threshold. Admission
uses the strict comparison `score > threshold`. In downstream comparisons, the
raised detector threshold matches the cascade's false-alarm count on the same
normal calibration windows; frozen thresholds are evaluated on separate queries.

Prepared candidates combine measured antenna backgrounds, simulated normal
responses and measured cable PD segments. They are semi-synthetic windows, not
naturally occurring antenna PD-event recordings. Training, validation, main and
design background-recording groups are disjoint. PD source groups are isolated
between training, validation and evaluation (37/19/38 segments); both evaluation
background groups reuse the same held-out PD pool. Evaluation outcomes informed
architecture and mixture selection during development. These data are not a new
blind external test. Parent-record confidence intervals retain the conditioning
specified in the manuscript; windows and repeated PD segments are not independent
acquisitions.

## Licenses

Author-owned code and model contributions are MIT licensed. Third-party notices
are retained in `THIRD_PARTY_NOTICES.md` and `licenses/`. Data licenses are
separate: source antenna material remains CC0; measured cable PD material and
the authors' added dataset contributions/documentation are CC BY 4.0 within
their respective scopes. See the data archive's `LICENSE.txt` and `SOURCES.txt`.

No credentials, correspondence, local absolute paths, CoMaST implementation,
ratio-search runs, backend fine-tuning exploration or historical manuscripts are
part of this release. Raw-to-all-input regeneration and full three-seed
retraining were not performed as part of packaging.
