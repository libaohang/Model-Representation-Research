# Model-Representation-Research
Investigate how transformer and diffusion models encode structured relationships

Two models are probed with linear probes:

- **Diffusion:** a DDPM U-Net trained on CelebA 64×64, probed for face attributes at 11 sites and 12 noise levels (`diffusion_experiments/`).
- **Transformer:** a 4-layer, 32-dimensional GPT trained on synthetic subject–verb agreement sentences, probed for subject number at every layer and training epoch (`transformer_experiments/`).

Both halves use the same probe, an L-BFGS logistic regression with L2 chosen on probe val (`common/linear_probe.py`), and the same figure style (`common/plot_style.py`). A difference between the two models therefore comes from the models, not from how they were probed. The MLP probes that each half's probe-choice pilot compares against the linear probe are shared too (`common/mlp_probe.py`).

Every result CSV and figure is committed under each folder's `results/`. Data, extracted features and checkpoints are not (they are gitignored). So there are two ways to reproduce:

- **Figures only:** rerun the `analyze_*` scripts. They read only the committed CSVs and take seconds to minutes.
- **Everything:** follow the stages below from the start.

## Setup

All commands assume Python 3.12 and a venv at the repo root:

```bash
cd Model-Representation-Research
python3 -m venv .venv
source .venv/bin/activate
pip install -r diffusion_experiments/requirements.txt -r transformer_experiments/requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True for the diffusion stages
```

`diffusion_experiments/requirements.txt` installs torch from the CUDA 12.8 index, which matches NVIDIA driver 570. With a different driver, change the `--extra-index-url` line. The default PyPI build may need a newer driver than you have, and torch then silently runs on the CPU. The transformer experiments only need the CPU.

## Diffusion experiments

**Run every command from `diffusion_experiments/`.** The scripts find their files from their own location, so this only matters for the relative paths written below.

### Inputs

| Input | How to get it | Where it goes |
|---|---|---|
| Model checkpoint (EMA weights, step 229407) | Download `ckpt_step_229407_ema_fp16.pt` from the link in `diffusion_model/CelebAcheckpoints/Download link.txt` (about 200 MB). Training it again takes about 35 h on an RTX A4000; see `diffusion_model/README.md`. | `diffusion_model/CelebAcheckpoints/` |
| CelebA images and labels | Stage 1 downloads them through torchvision. If Google Drive's download quota blocks it, download the six files yourself from the official CelebA Google Drive: `img_align_celeba.zip`, `list_attr_celeba.txt`, `identity_CelebA.txt`, `list_bbox_celeba.txt`, `list_landmarks_align_celeba.txt` and `list_eval_partition.txt`. Unzip the images in place; torchvision checks the md5 sums. | `data/celeba/` (1.8 GB) |

The extracted features need about 14 GB:

| Folder | Size |
|---|---|
| `data/features/` | 6.2 GB |
| `data/features_random/` | 6.2 GB |
| `data/features_random_seed1/` | 1.1 GB |
| `data/features_pixels/` | 180 MB |

### Stages

Feature extraction and the probe grids need a CUDA GPU. Run the long stages in `tmux`, so they survive a dropped connection.

**All stages in one command:** `./run_all.sh` runs the rows below in order and stops at the first failure. It numbers its 10 scripts 1–10, and `./run_all.sh 8` resumes from the eighth. It checks for the checkpoint and a CUDA build of torch before it starts. Each script's output goes to `logs/` (gitignored), with one line per stage and its duration in `logs/run_all.log`. It uses the `python` on your PATH, so activate the venv first. Run it in `tmux`; it takes several hours, about 2.5 h of that in the confound grid.

| Stage | Command | Writes |
|---|---|---|
| 1. Extract features | `python probes/extract_features.py` | `data/features/{valid,test}/t*.pt`: 12 timesteps × 11 sites, mean-pooled. Also the labels file `labels.pt`, which every later stage reads. |
| 2. Experiment 1: probe choice (optional) | `python probes/probe_training.py` (about 4 min on an RTX A4000) | `results/probe_choice.txt`: linear probe against MLPs of width 32–256 at t=100, the reason the grids use a linear probe |
| | `python experiments/probe_grid.py` | `results/probe_grid.csv` |
| | `python experiments/analyze_grid.py` | heatmap and slice figures, `results/emergence.csv` |
| 3. Experiment 2: baselines | `python experiments/baselines.py` | Extracts the random-weight and noised-pixel features first, skipping any that already exist. Then writes `results/probe_grid_random.csv`, `probe_grid_random_seed1.csv`, `probe_grid_pixels.csv`, `probe_width64.csv` and `probe_heldout.csv`. |
| | `python experiments/analyze_baselines.py` | gain, baseline and site-profile figures, `results/gain.csv`, `results/emergence_pixels.csv` |
| 4. Experiment 3: choose attribute pairs | `python probes/attribute_correlation.py` | `results/attribute_pairs.csv`, correlogram and pair-selection figures |
| 5. Experiment 3: confound grid | `python -u experiments/confound_grid.py` (about 2.5 h on an RTX A4000) | `results/confound_pairs.csv`, `confound_grid_pixels.csv`, `confound_grid.csv` |
| 6. Experiment 3: label check | `python experiments/conflict_images.py` | `results/confound/conflict_*.png` |
| 7. Experiment 3: figures | `python experiments/analyze_confound.py` | `results/confound/` figures, `summary.csv` and `layer_table.csv` |

Order matters only where one stage reads another's output:

- Stage 1 comes first. Stages 2–6 all need its `labels.pt`, and stages 2, 3 and 5 also need its features. The probe-choice run in stage 2 only informs the choice of probe; nothing reads its output.
- Stage 5 compares its results with `probe_heldout.csv` from stage 3.
- Stage 6 uses the same test images as stage 5, but doesn't read its output.

**Figures only:** `analyze_grid.py`, `analyze_baselines.py` and `analyze_confound.py` read only CSVs in `results/`, so they run on a fresh clone. `attribute_correlation.py` and `conflict_images.py` read CelebA's labels and images, so they need stage 1 first.

## Transformer experiments

**Run every command from `transformer_experiments/`.** `dataset/make_dataset.py` uses a relative import and writes to a relative `data/` path, so it only works as `python -m dataset.make_dataset` from this folder. The other scripts work from anywhere.

### Inputs

There is nothing to download:

- **Dataset:** generated with a fixed seed (`seed=1` in `make_dataset.py`), so every run gives the same splits.
- **GPTs:** trained in stage 2, on the CPU, in about 17 minutes per seed.

### Stages

**All stages in one command:** `./run_all.sh` runs stages 1–5 in order and stops at the first failure; `./run_all.sh 4` resumes from stage 4, and `SEEDS="0 1" ./run_all.sh` trains fewer seeds. Training output goes to `results/train_seed<s>.log`, the other stages log to `logs/` (gitignored), and `logs/run_all.log` gets one line per stage with its duration. Activate the venv first. With 5 seeds it takes about 3 h on the CPU, about 32 min of that in the probe-choice pilot.

| Stage | Command | Writes |
|---|---|---|
| 1. Dataset | `python -m dataset.make_dataset` (about 25 s) | `data/trainGPT.npz`, `valGPT_trainProbe.npz` (LM val and probe train), `testGPT.npz`, `valProbe.npz` and `testProbe.npz` |
| 2. Train the GPTs | `mkdir -p results; for s in 0 1 2 3 4; do python -u training/train_gpt.py --seed $s > results/train_seed$s.log 2>&1; done` (about 17 min per seed) | `models/model_32dim_4heads/seed<s>/GPT_<e>epochs.npz` for epochs 0–6 (epoch 0 is the untrained network), plus `results/lm_by_epoch_seed<s>.csv` |
| 3. Probe choice (optional) | `python -u probes/probe_choice.py --seed 0 --epoch 1` (about 32 min on the CPU) | `results/probe_choice.txt`: linear probe against MLPs of width 32–256 at every layer, on the real labels and the control task, the reason the other stages use a linear probe. Needs seed 0 from stage 2; nothing reads its output, so `run_all.sh` skips it when seed 0 isn't trained. |
| 4. Probe every checkpoint | `python -u experiments/probe_epochs.py` (about 10.5 min per seed) | `results/probe_by_epoch.csv`: the normal, mismatch, rest, nonce and control probes for every seed × epoch × layer. Also merges the per-seed LM files into `results/lm_by_epoch.csv`. |
| 5. Figures | `python experiments/analyze_epochs.py` | `results/plots/` figures A–G, a full-width copy of G and the control-task appendix (PDF and PNG), plus `results/headline_epochs.csv` |

`--seed` sets the GPT's initialization and data order; the data split stays fixed. `probe_epochs.py` uses every `seed*` folder it finds, so you can train fewer seeds.

**Single-checkpoint tables (optional):** these print one checkpoint's per-layer table without writing files. `--seed` defaults to 0 and `--epoch` to 1.

```bash
python probes/control_task.py --seed 0 --epoch 1
python experiments/attractor_mismatch.py --seed 0 --epoch 1
python experiments/nonce.py --seed 0 --epoch 1
```

**Figures only:** `analyze_epochs.py` reads only `results/probe_by_epoch.csv` and `results/lm_by_epoch.csv`.

**Other files in `results/`:**

- `probe_choice.txt`: the output of stage 3. Each probe's regularization is chosen on probe val; the summary table reports probe test accuracy and selectivity (real-task minus control-task test accuracy). Because every probe's train–val gap stays under 2 points here, the choice of the linear probe rests on selectivity, not on the gap used by the diffusion pilot.
- `train_seed<s>.log`: the training output of stage 2. Its per-epoch numbers are also in `lm_by_epoch_seed<s>.csv`; only the log has the time per epoch and the final LM test-set numbers.
- `lbfgs_seed0_epoch1.txt` and `adamw_reference_seed0_epoch1.txt`: the single-checkpoint tables for seed 0, epoch 1, with the current L-BFGS probe and with the AdamW probe these experiments used before. They show that the switch to L-BFGS doesn't lower probe val accuracy at any layer (the AdamW scripts reported val accuracy only). The AdamW scripts are no longer in the repo; they are the versions before commit `87f2421`. Both tables come from an earlier draw of the dataset: before commit `03585df`, `dataset/generate.py` picked some words in an order that changed with every Python process, so that draw can't be regenerated. They still compare the two probes on the same data, but their numbers don't match the other files in `results/`, which come from the fixed generator.

## Figures

Each row is one figure, or one family of figures with a file per attribute or pair (`<attribute>` / `<target>` in the name). Paths are relative to each experiment folder. **Reads** lists everything the script loads to draw that figure.

Every plot is saved twice, as a vector PDF for the report and as a PNG preview next to it (`common/plot_style.py`, `saveFigure`). The PDFs carry no creation date, so rerunning a script on unchanged inputs leaves them byte-identical. The one exception is the `conflict_<target>` label-check grids: they are CelebA photos, so they are PNG only.

### Diffusion (`diffusion_experiments/`)

| Figure | Script | Reads |
|---|---|---|
| `results/plots/heatmap_<attribute>.pdf` (8): probe accuracy, timestep × site | `experiments/analyze_grid.py` | `results/probe_grid.csv` |
| `results/plots/slices_by_timestep.pdf` | `experiments/analyze_grid.py` | `results/probe_grid.csv` |
| `results/plots/slices_by_site.pdf` | `experiments/analyze_grid.py` | `results/probe_grid.csv` |
| `results/plots/gain_<attribute>.pdf` (8): gain over the baselines | `experiments/analyze_baselines.py` | `results/probe_grid.csv`, `probe_grid_random.csv`, `probe_grid_pixels.csv` |
| `results/plots/baselines_<attribute>.pdf` (8) | `experiments/analyze_baselines.py` | `results/probe_grid.csv`, `probe_grid_random.csv`, `probe_grid_pixels.csv` |
| `results/plots/site_profile.pdf`: one attribute per row, stacked | `experiments/analyze_baselines.py` | `results/probe_grid.csv`, `probe_grid_random.csv`, `probe_grid_random_seed1.csv` |
| `results/plots/attribute_correlogram.pdf` | `probes/attribute_correlation.py` | no CSV: CelebA labels from `data/features/{valid,test}/labels.pt` (stage 1) |
| `results/plots/attribute_pair_selection.pdf` | `probes/attribute_correlation.py` | no CSV: `labels.pt`, as above |
| `results/confound/gap_<target>.pdf` (5) | `experiments/analyze_confound.py` | `results/confound_grid.csv` |
| `results/confound/accuracy_<target>.pdf` (5) | `experiments/analyze_confound.py` | `results/confound_grid.csv`, `confound_grid_pixels.csv` |
| `results/confound/overlap_<target>.pdf` (5) | `experiments/analyze_confound.py` | `results/confound_grid.csv` |
| `results/confound/conflict_<target>.png` (5): label check | `experiments/conflict_images.py` | no CSV: the CelebA images in `data/celeba/` and `labels.pt`; the test split is rebuilt in code |

`analyze_baselines.py` also loads `probe_width64.csv` and `probe_heldout.csv`, but only for the checks it prints, so they don't affect any figure. It won't run without them.

### Transformer (`transformer_experiments/`)

| Figure | Script | Reads |
|---|---|---|
| `results/plots/A_layer_curves.pdf`: probe test accuracy and fixed-L2 log loss by layer, one line per epoch; the log-loss band runs from the lowest to the highest seed, since mean − std goes below zero on its log axis | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv` |
| `results/plots/B_epoch_layer_heatmap.pdf` | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv` |
| `results/plots/C_attractor_nonce_gaps.pdf` | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv` |
| `results/plots/D_lm_behaviour.pdf` | `experiments/analyze_epochs.py` | `results/lm_by_epoch.csv` |
| `results/plots/E_attractor_mismatch_vs_rest.pdf`: last-attractor-mismatched vs rest, accuracy and fixed-L2 margin by layer, each seed at its headline epoch | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv`, `lm_by_epoch.csv` (for the headline epochs) |
| `results/plots/F_normal_vs_nonce.pdf`: normal vs nonce, same layout as E | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv`, `lm_by_epoch.csv` |
| `results/plots/G_normal_vs_control.pdf`: subject number vs the control task, same layout as E | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv`, `lm_by_epoch.csv` |
| `results/plots/G_normal_vs_control_wide.pdf`: the same figure at full text width, legend in one row | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv`, `lm_by_epoch.csv` |
| `results/plots/appendix_control_task.pdf` | `experiments/analyze_epochs.py` | `results/probe_by_epoch.csv` |
