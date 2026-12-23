# BADGR

**Bundle Adjustment Diffusion Conditioned by GRadients for Wide-Baseline Floor Plan Reconstruction**  
Yuguang Li, Ivaylo Boyadzhiev, Zixuan Liu, Linda Shapiro and Alex Colburn · CVPR 2025

[Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_BADGR_Bundle_Adjustment_Diffusion_Conditioned_by_Gradients_for_Wide-Baseline_Floor_CVPR_2025_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Li_BADGR_Bundle_Adjustment_CVPR_2025_supplemental.pdf) · [Installation](#installation) · [Demo](#demo) · [Benchmarks](#run-a-benchmark) · [Training](#train) · [Results](#results)

BADGR refines floor plans and camera positions using diffusion conditioned on bundle adjustment (BA). The benchmark starts with an initial layout, camera poses and panorama observations. To try the model without a dataset, run the two-camera [demo](#demo).

| Script | Purpose | What it produces |
| --- | --- | --- |
| [`scripts/infer.py`](scripts/infer.py) | Refine the demo room or a benchmark split | One NumPy prediction per floor and PNG previews |
| [`scripts/eval.py`](scripts/eval.py) | Score a complete split against reference geometry | A JSON report and PNG comparisons |
| [`scripts/train.py`](scripts/train.py) | Train on RPLAN or FloorPlan60K | Checkpoints, training logs and previews |

## Installation

Run the commands from the directory containing `install.sh`. Use Linux and Python 3.11. Inference supports CPU and CUDA. For GPU inference or training, install the CUDA 11.8 toolkit with `nvcc`, cuBLAS, cuSPARSE and cuSOLVER. Make the GPU visible during installation so Theseus can compile its CUDA extensions.

On Debian or Ubuntu with Python 3.11 available, install the system packages and create an isolated environment.

```bash
sudo apt-get update
sudo apt-get install git build-essential python3.11-dev python3.11-venv \
    libopenblas-dev libsuitesparse-dev libopenmpi-dev openmpi-bin

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
bash install.sh
```

[install.sh](install.sh) installs [the pinned dependencies](requirements.txt) and builds [BADGR’s Theseus fork](https://github.com/yuguang-li/theseus-ai) and [torchinterp1d](https://github.com/aliutkus/torchinterp1d). Activate the environment again with `source .venv/bin/activate` in a new terminal. If you installed on CPU and later move to a GPU, run `bash install.sh --rebuild` with the GPU visible.

## Demo

```bash
python scripts/infer.py --config model_configs/config_rplan_512.py --demo
```

The first run downloads the RPLAN 125k checkpoint (about 338 MB) and generates a synthetic room. Open **`outputs/benchmark/rplan_predictions_demo/demo.png`** to compare the initial and refined walls and cameras. The coordinates are in `demo.npy` beside the image. Demo runs use a separate directory and need no scoring references.

To try the FloorPlan60K checkpoint, use `python scripts/infer.py --config model_configs/config_floorplan60k_1k.py --demo`.

## Run a benchmark

Choose a dataset and run both commands in order. Inference downloads its checkpoint and input ZIP as needed. Evaluation downloads the shared scoring archive. The [downloader](badgr/utils/download.py) checks SHA-256 hashes and reuses cached files. You can also [place the files manually](#benchmark-files).

### RPLAN

```bash
python scripts/infer.py --config model_configs/config_rplan_512.py
python scripts/eval.py --config model_configs/config_rplan_512.py
```

This runs the released 125k model on 999 simulated eight-room plans. Open `outputs/benchmark/rplan_scores.json` for the scores.

### ZInD

```bash
python scripts/infer.py --config model_configs/config_floorplan60k_1k.py
python scripts/eval.py --config model_configs/config_floorplan60k_1k.py
```

This runs the FloorPlan60K model on 274 floors from 147 ZInD tours. Open `outputs/benchmark/zind_scores.json` for the scores.

### Read the outputs

Under `outputs/benchmark/`, look for the following files. Replace `<dataset>` with `rplan` or `zind` for the released models.

| Path | Contents |
| --- | --- |
| `<dataset>_predictions/<floor>.npy` | Normalized XY coordinates. Camera rows start at index 100 on RPLAN and 300 on ZInD. Use the manifest counts to skip padding. |
| `<dataset>_predictions/previews/<floor>.png` | Initial and refined geometry at the same scale |
| `<dataset>_scores.json` | `summary.selected` gives the benchmark scores after exclusions. `summary.all` covers all successful alignments. `floors` lists individual results and failures. |
| `<dataset>_scores_previews/<floor>.png` | Prediction and ground truth |

For a quick check, copy the config, set `TEST_LIMIT = 1` and `TEST_BATCH = 1`, then run inference with the copy. Set `TEST_DEVICE = "cpu"` to force CPU execution. The output directory ends in `_smoke`. Evaluation requires a complete run, so use the original config for both benchmark commands.

### Benchmark files

For offline runs, place the downloaded files in the directories below and keep the ZIPs compressed. Only use trusted scoring references and training caches because they contain pickled data.

| Dataset | Checkpoint in `ckpts/` | Input ZIP in `outputs/benchmark/` |
| --- | --- | --- |
| ZInD | [fp60k_1k_ema.pt](https://drive.google.com/file/d/1OZ_2_e4EDK3N_M0IaHpILWSfiBpELzRO/view) | [zind_d2_v2.zip](https://drive.google.com/file/d/19XO25VnjMajxrEuma4ZUqZjBZ6ng90nH/view?usp=drive_link) |
| RPLAN | [rplan_ema_125k.pt](https://drive.google.com/file/d/1AxTHxnsM3ji6wyO_ONcWmTdGdJ6tiSqd/view?usp=drive_link) | [rplan_d2_v2.zip](https://drive.google.com/file/d/1_FFZKvb2U4GrX9zlGjfIMEiUGwSfmKVq/view?usp=drive_link) |

Both datasets use [zind_rplan_evaluation_ground_truth.zip](https://drive.google.com/file/d/1r2JPG8Oz3YfQAZTwUixKW-A6NXC2X8An/view?usp=sharing) in `references/`. It contains the reference geometry and ZInD exclusion list. Evaluation prefers existing extracted references under `references/rplan/` or `references/zind/`. For extracted ZInD references, also supply `references/zind_eval_invalid.txt`.

The [`.env`](.env) file supplies relative paths and download links. Include this hidden file when copying the release. Shell variables override these defaults. Set `BADGR_CHECKPOINTS`, `BADGR_BENCHMARK`, `BADGR_REFERENCES` or `BADGR_EXPERIMENTS` to move the corresponding directories. Relative storage paths start at the release root.

## Train

Use a CUDA GPU and separate training data. The benchmark ZIPs contain fixed test inputs. The two training configs start from scratch and run until stopped by default. For a short test, set `TRAIN_MAX_STEPS = 1` in the chosen config. This still prepares the training data.

### Get RPLAN

[Request RPLAN from the authors](https://docs.google.com/forms/d/e/1FAIpQLSfwteilXzURRKDI5QopWCyOGkeb_CFFbRwtQ0SOPhEg0KGSfw/viewform) and follow their data terms. The [RPLAN training config](model_configs/config_rplan_1k.py) holds out eight-room plans. It uses batch size 8 and a larger model capacity than the released RPLAN checkpoint.

Training checks these sources in order.

1. Prepared caches in `RPLAN_PROCESSED_DIR` (default `datasets/rplan/processed/`) named `rplan_train_8_v2_300.pk` and `rplan_8_v2_300.npz`.
2. A `list.txt` manifest and `rplan_json/` in the same directory.
3. Numbered PNGs in `RPLAN_PNG_DIR` (default `datasets/rplan/floorplan_dataset/`). Training downloads the [House-GAN++ reader](https://github.com/sepidsh/Housegan-data-reader/tree/ff0046ea3c2cc25876f536879ce662c07f71928c) to convert the images. Set `JOBS` to change the default of eight conversion workers.
4. A cached `outputs/rplan_source.zip` or the archive configured by `RPLAN_SOURCE_URL`. Set `RPLAN_SOURCE_URL=` in `.env` to disable the automatic archive download.

Use a fresh writable processed directory when changing the data split. Building the cache for 57,000 plans can take over an hour and the uncompressed arrays require about 35 GiB.

```bash
python scripts/train.py --config model_configs/config_rplan_1k.py
```

After training saves a checkpoint, use the same 1K config for inference and evaluation. These commands write to `rplan_1k_predictions/` and `rplan_1k_scores.json` under `outputs/benchmark/`.

```bash
python scripts/infer.py --config model_configs/config_rplan_1k.py
python scripts/eval.py --config model_configs/config_rplan_1k.py
```

### FloorPlan60K

Set `ZILLOW_PROCESSED_DIR` in `.env` to the processed FloorPlan60K directory (default `datasets/zillow/`). The [FloorPlan60K config](model_configs/config_floorplan60k_1k.py) uses batch size 1. Supply one of the following layouts.

- **Prepared cache** includes `zillow_train_8_v2_300.pk` and `zillow_train_8_v2_300.npz`. The loader also uses `zillow_train_8_v2_300_panos.npz` and `zillow_skip_ids.json` when present. Keep the matching `zillow_train_8_v2/` directory to reuse the extracted arrays. First extraction needs about 43 GiB of free disk space for the original training set.
- **Cleaned plans** include `clean/*.pk` and `all_v2_300.txt`. Each line contains a pickle filename and floor ID separated by a comma. The first run builds the cache. Use a fresh writable directory when changing the list. Only use trusted pickle files.

Some legacy caches contain more scales than retained floor plans. The loader warns and preserves the original indexing for those caches. To align scales with retained plans, rebuild in a fresh directory using the cleaned plans and manifest.

```bash
python scripts/train.py --config model_configs/config_floorplan60k_1k.py
```

After training saves a checkpoint, add `--local` to both commands to keep the results separate from the released ZInD model. Look for `zind_local_predictions/` and `zind_local_scores.json`.

```bash
python scripts/infer.py --config model_configs/config_floorplan60k_1k.py --local
python scripts/eval.py --config model_configs/config_floorplan60k_1k.py --local
```

### Checkpoints and logs

Each run writes its config, logs, `progress.csv`, previews and checkpoints to `experiments/<name>/openai_*/`. The name comes from the config filename without `config_` or `.py`. A one-step run should produce finite `loss` and `grad_norm` values plus `model000000.pt`, `ema_0.9999_000000.pt` and `opt000000.pt`.

Inference uses the newest saved exponential moving average (EMA) for the chosen config when `WEIGHT_PATH = None` or you pass `--local`. It checks for a matching optimizer file. To load a standalone checkpoint, pass `--local path/to/checkpoint.pt` to inference and just `--local` to evaluation. Choose the config that matches the checkpoint. The released RPLAN model uses 100 vertex slots and 15 camera slots, while both training configs use 300 and 30.

The training workflows have been checked on small subsets. Training to convergence has yet to be verified. The [results](#results) below use the released checkpoints.

## Configuration

Copy a file from [model_configs](model_configs/) and pass the copy to `--config`. Keep one literal assignment per setting. The [config reader](badgr/config_loader.py) accepts quoted strings, numbers, flat lists, booleans and `None`. Use the same file for inference and evaluation.

| Setting | Effect |
| --- | --- |
| `TEST_MODE` | `"badgr"` runs 20 diffusion steps with BA. `"ba-only"` runs up to 100 BA iterations without a checkpoint. `"no-ba"` needs a separately trained checkpoint in `TEST_PLAIN_WEIGHTS`. Each mode has its own output paths. |
| `TEST_INITIAL` | Set to `True` and run evaluation to score the initial geometry without inference. The report ends in `_initial_scores.json`. |
| `TEST_BATCH`, `TEST_SEED` | Keep the defaults for comparable scores. RPLAN uses batch size 8 and ZInD uses 4. Only BADGR on ZInD adds a seeded perturbation, with seed 0 by default. |
| `TEST_PREVIEW_COUNT` | Number of floors to draw during inference and evaluation. Defaults to 1. Use 0 to disable previews. The demo always writes its PNG. |
| `TEST_WORKERS` | Number of evaluation processes. Set to 1 for sequential scoring. |
| `TRAIN_BATCH_SIZE` | Select a batch that fits GPU memory. RPLAN accepts sizes 1 to 8 or multiples of 8. Training drops incomplete batches. |
| `TRAIN_MAX_STEPS` | Use a positive integer for a bounded run or `None` to continue until stopped. |
| `TRAIN_PREVIEW_INTERVAL` | Draw the first training example at step 0 and every 1,000 steps by default. Use 0 to disable previews. |

## Results

These numbers measure refinement of the supplied layouts and camera poses. Each input ZIP fixes the floor set, camera selection, wall correspondences and initial geometry. The table shows mean errors before and after refinement, averaged over floors. Lower is better.

| Benchmark | Floors for poses / walls | Initial translation | BADGR translation | Initial visible wall | BADGR visible wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| RPLAN 125k | 999 / 999 | 3.213% | 0.332% | 1.699% | 0.264% |
| ZInD | 270 / 268 | 18.24 cm | 10.83 cm | 10.888 cm | 6.469 cm |

**RPLAN** uses simulated observations and a fixed draw of camera and wall perturbations. The archive covers 999 eight-room plans from the larger test set. The default wall filter includes front doors to match the average edge count in Table 2. Set `TEST_INCLUDE_FRONT_DOOR = False` to exclude them.

**ZInD** starts from an assisted CoVisPose+ initialization. The [initializer](badgr/data/zind/covisibility.py) can filter camera pairs against reference poses and fall back to annotations. The input ZIP cannot establish how often this happened. The benchmark therefore measures refinement given those inputs. The available split and camera selections differ from the original paper run. Four floors are excluded from scoring and two additional floors have no visible walls.

The [scorer](badgr/evaluation/metrics.py) aligns camera and layout geometry separately. It computes wall error by projecting the midpoint displacement onto the predicted wall normal. The report gives means, medians, standard deviations and 90th percentiles. For a fair comparison, use the same input ZIP, exclusions and wall filter, and report any alignment failures.

### Input format

Each `badgr-homes-v2` ZIP contains `test.json` and `homes/<home_id>.npz`. The manifest records file checksums, floor IDs, camera and polygon counts, vertex counts and noise seed offsets. Each NumPy key has the form `<floor_id>/<field>`. The [reader](badgr/data/floorplan_io.py) also accepts extracted home directories and converts v1 data as it loads.

V, R and P denote active vertices, polygons and cameras. Coordinates and camera heights use the same normalized floor frame. The [floor plan reader](badgr/data/floorplan_io.py) checks each home against the manifest and validates the floor arrays. The [model input adapter](badgr/model/inputs.py) builds padding, model features, attention masks, edge connections and coordinate sharing rules from these arrays.

| Field | Shape | Meaning |
| --- | --- | --- |
| `vertices_init` | V × 2 | Initial XY vertices in polygon order. Each vertex starts one directed edge. |
| `camera_translations_init` | P × 2 | Initial XY positions. Camera IDs follow row order. |
| `camera_rotations` | P × 2 | Fixed heading vectors in sine, cosine order. |
| `camera_heights` | P | Relative heights used for floor projection. |
| `wall_angles_deg` | V | Fixed directed wall angles in degrees. |
| `polygon_vertex_counts` | R | Length of each closed polygon ring. Counts sum to V. |
| `polygon_classes` | R | Semantic class of each polygon, including rooms and openings. |
| `polygon_adjacency` | R × R | Boolean connectivity used for graph attention. |
| `floor_boundary_rows` | P × 512 | Floor-boundary pixel rows in a 256 × 512 panorama. ZInD uses every other angular sample, multiplied by 256/π and shifted by 128. |
| `column_to_wall` | P × 512 | Zero-based global edge index per column. A value of −1 means unmatched. The owning polygon provides the semantic class. |
| `valid_mask` | P × 512 | Boolean mask of correspondences used by bundle adjustment. Some assigned edges are excluded from projection. |

## Citation

```bibtex
@inproceedings{li2025badgr,
  author    = {Li, Yuguang and Boyadzhiev, Ivaylo and Liu, Zixuan and Shapiro, Linda and Colburn, Alex},
  title     = {{BADGR}: Bundle Adjustment Diffusion Conditioned by {GRadients} for Wide-Baseline Floor Plan Reconstruction},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```

## License

See [LICENSE](LICENSE) for BADGR's original code and [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream credits, license texts and dependency licenses.
