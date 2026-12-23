# BADGR

**Bundle Adjustment Diffusion Conditioned by GRadients for Wide-Baseline Floor Plan Reconstruction**

Yuguang Li, Ivaylo Boyadzhiev, Zixuan Liu, Linda Shapiro, Alex Colburn<br>
**CVPR 2025 Highlight**

## Links

[Project Page](https://badgr-diffusion.github.io/) · [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_BADGR_Bundle_Adjustment_Diffusion_Conditioned_by_Gradients_for_Wide-Baseline_Floor_CVPR_2025_paper.pdf) · [Supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Li_BADGR_Bundle_Adjustment_CVPR_2025_supplemental.pdf) · [Video](https://www.youtube.com/watch?v=sRZVrJ5g43k)

![ZInD floor plan and camera positions before and after BADGR refinement, alongside ground truth. Colored stars correspond to the panoramas below.](docs/zind-qualitative.png)

**[Qualitative result on ZInD](https://badgr-diffusion.github.io/static/quant_examples/quals_s5.png).** BADGR uses floor boundaries from panoramas to refine wall and camera positions together. The panels show the CoVisPose initialization (left), BADGR’s prediction (center) and ground truth (right).

## Quick Start

### Installation

Use **Linux and Python 3.11**. Both demos run on CPU or CUDA. On Ubuntu or Debian with Python 3.11 available, install the system dependencies first.

```bash
sudo apt-get update
sudo apt-get install git build-essential python3.11-dev python3.11-venv \
    libopenblas-dev libsuitesparse-dev libopenmpi-dev openmpi-bin
```

For GPU inference or training, install the CUDA 11.8 toolkit with `nvcc`, cuBLAS, cuSPARSE and cuSOLVER. Keep the GPU visible while running `install.sh` so Theseus can build its CUDA extensions.

```bash
git clone https://github.com/yuguang-li/badgr_release.git
cd badgr_release
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
bash install.sh
```

See the [installation notes](docs/configuration.md#installation-notes) for upgrades, GPU rebuilds and a quick installation check.

### Demo

Choose either [demo](badgr/demo.py). The first run downloads the selected checkpoint. Both examples run without the benchmark archives.

**ZInD** uses the FloorPlan60K model on tour 0629, floor 2, with one panorama in each of 10 rooms.

```bash
python scripts/infer.py --config model_configs/config_floorplan60k_1k.py --demo
```

**RPLAN** uses the 125k model on a synthetic eight-room apartment with 15 cameras and deliberately noisy starting positions.

```bash
python scripts/infer.py --config model_configs/config_rplan_512.py --demo
```

Find the [layout comparison](docs/configuration.md#cvpr-previews) and predicted coordinates in `outputs/benchmark/zind_predictions_demo/` or `outputs/benchmark/rplan_predictions_demo/`.

## Pretrained Models & Benchmarks

### Benchmark files

Inference downloads the selected checkpoint to `ckpts/` and the input ZIP to `outputs/benchmark/`. It verifies SHA-256 checksums and reuses local files.

| Benchmark | Pretrained model | Input ZIP | Mean translation error | Mean wall error |
| --- | --- | --- | ---: | ---: |
| [RPLAN](docs/benchmarks.md#rplan-results) | [RPLAN 125k](https://drive.google.com/file/d/1AxTHxnsM3ji6wyO_ONcWmTdGdJ6tiSqd/view?usp=drive_link) | [rplan_d2_v2.zip](https://drive.google.com/file/d/1_FFZKvb2U4GrX9zlGjfIMEiUGwSfmKVq/view?usp=drive_link) | 3.213% → 0.332% | 1.699% → 0.264% |
| [ZInD](docs/benchmarks.md#zind-results) | [FloorPlan60K 361k](https://drive.google.com/file/d/1OZ_2_e4EDK3N_M0IaHpILWSfiBpELzRO/view) | [zind_d2_v2.zip](https://drive.google.com/file/d/19XO25VnjMajxrEuma4ZUqZjBZ6ng90nH/view?usp=drive_link) | 18.24 → 10.83 cm | 10.888 → 6.469 cm |

The table shows errors **before → after** BADGR refinement on the released inputs. RPLAN uses simulated observations on 999 plans and includes front doors in wall scoring. ZInD starts from an assisted CoVisPose+ initialization and scores 270 floors for camera poses and 268 for visible walls. See the [benchmark guide](docs/benchmarks.md#results) for comparisons with the paper, exclusions and limitations.

### Infer

Choose one dataset. Inference uses CUDA when available and CPU otherwise. It saves one NumPy file per floor in `outputs/benchmark/<dataset>_predictions/`.

```bash
# RPLAN
python scripts/infer.py --config model_configs/config_rplan_512.py

# ZInD
python scripts/infer.py --config model_configs/config_floorplan60k_1k.py
```

To test a smaller run, see [one floor on CPU](docs/configuration.md#try-one-floor-on-cpu).

### Evaluate

After inference finishes, run the matching command. Evaluation downloads the [scoring references](docs/benchmarks.md#scoring-references) separately and writes `outputs/benchmark/<dataset>_scores.json`.

```bash
# RPLAN
python scripts/eval.py --config model_configs/config_rplan_512.py

# ZInD
python scripts/eval.py --config model_configs/config_floorplan60k_1k.py
```

See [checkpoint checksums](docs/benchmarks.md#checkpoint-downloads-and-checksums), [inference modes](docs/benchmarks.md#switching-inference-modes) and [configuration options](docs/configuration.md) for custom runs.

## Training

Training from scratch requires a GPU and separate training data. Choose one dataset.

**RPLAN** — [Request access and set up the data directories](docs/training.md#get-rplan). Use the 1k config for training. The released 512 config supports inference and evaluation only.

```bash
python scripts/train.py --config model_configs/config_rplan_1k.py
```

**FloorPlan60K** — Set `ZILLOW_PROCESSED_DIR` in [`.env`](.env) to the directory containing [processed plans or a prepared cache](docs/training.md#floorplan60k).

```bash
python scripts/train.py --config model_configs/config_floorplan60k_1k.py
```

Set `TRAIN_BATCH_SIZE` and `TRAIN_MAX_STEPS` in the chosen config. By default, training runs until stopped and writes logs and checkpoints to `experiments/<config name>/openai_*/`. The [training guide](docs/training.md) covers data preparation, short verification runs and [evaluating your own checkpoints](docs/training.md#use-your-own-checkpoints). Training to convergence remains unverified.

## Citation & License

If you use BADGR in your research, please cite the [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_BADGR_Bundle_Adjustment_Diffusion_Conditioned_by_Gradients_for_Wide-Baseline_Floor_CVPR_2025_paper.pdf).

```bibtex
@inproceedings{li2025badgr,
  author    = {Li, Yuguang and Boyadzhiev, Ivaylo and Liu, Zixuan and Shapiro, Linda and Colburn, Alex},
  title     = {{BADGR}: Bundle Adjustment Diffusion Conditioned by {GRadients} for Wide-Baseline Floor Plan Reconstruction},
  booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
  year      = {2025},
  pages     = {16785--16795}
}
```

BADGR’s original code is licensed under [CC BY-NC-ND 4.0](LICENSE). This implementation builds on [guided-diffusion](https://github.com/openai/guided-diffusion). See [Third-party notices](THIRD_PARTY_NOTICES.md) for upstream credits and licenses.
