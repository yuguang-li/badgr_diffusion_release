# Training BADGR

Both datasets support training from scratch. The training config selects the dataset. Edit `TRAIN_BATCH_SIZE` and `TRAIN_MAX_STEPS` in that file. Leave `TRAIN_MAX_STEPS = None` to train until stopped. Logs and checkpoints go to `experiments/<config name>/openai_*/`.

**What we tested.** On an RTX A6000, we ran 8 optimizer updates on 52 RPLAN plans (batch 8) and 18 updates on 16 FloorPlan60K plans (batch 1). Both runs crossed an epoch boundary. The RPLAN run covered JSON preprocessing, cached loading, CUDA rendering and bundle adjustment.

Inference loaded the latest EMA from each run, and evaluation scored 9 RPLAN plans and 6 ZInD floors. The [full benchmark scores](benchmarks.md#results) use released checkpoints. Training to convergence remains unverified.

## RPLAN

The [RPLAN config](../model_configs/config_rplan_1k.py) trains from scratch on one GPU and holds out eight-room plans. You don’t need a pretrained checkpoint, Zillow data or precomputed panoramas.

Follow the [GPU installation instructions](../README.md#installation) with CUDA 11.8 on `PATH`. If BADGR is already installed, activate the environment with `source venv/bin/activate`. For a CPU-only installation, run `bash install.sh --rebuild` with the GPU visible before training.

### Get RPLAN

[Request RPLAN from the authors](https://docs.google.com/forms/d/e/1FAIpQLSfwteilXzURRKDI5QopWCyOGkeb_CFFbRwtQ0SOPhEg0KGSfw/viewform). Their terms prohibit redistribution in any format. Inference and evaluation use [separate benchmark files](../README.md#benchmark-files).

Training uses these defaults from [`.env`](../.env). Relative paths start at the repository root. Exported shell variables take precedence.

| Setting | Default directory | Contents |
| --- | --- | --- |
| `RPLAN_PROCESSED_DIR` | `datasets/rplan/processed/` | Writable directory for the manifest, JSON plans and training caches |
| `RPLAN_PNG_DIR` | `datasets/rplan/floorplan_dataset/` | Numbered PNGs, needed only when starting from raw data |
| `BADGR_OUTPUTS` | `outputs/` | Cached `rplan_source.zip` for offline use |

If you have processed plans or a restored backup, point `RPLAN_PROCESSED_DIR` at the directory containing `list.txt` and `rplan_json/` or the matching cache pair. Use a fresh directory when changing the dataset or split.

For 57,000 plans, building the cache can take over an hour. The uncompressed arrays alone need about 35 GiB.

### Start training

The default is `TRAIN_BATCH_SIZE = 8`. For a short run, set `TRAIN_MAX_STEPS = 3` in the config before running the command.

```bash
python scripts/train.py --config model_configs/config_rplan_1k.py
```

Training prepares the data automatically, checking these sources in order.

1. **Caches.** The loader reuses `rplan_train_8_v2_300.pk` and `rplan_8_v2_300.npz` in `RPLAN_PROCESSED_DIR`. It extracts missing `.npy` arrays into `rplan_8_v2_300/` for memory-mapped access. Only load trusted caches. Older `rplan_train_8_v2.pk` files use a different layout.
2. **JSON plans.** The loader reads `rplan_json/` in the order given by `list.txt`, saves the cache pair and trains directly from memory.
3. **Numbered PNGs.** If `RPLAN_PNG_DIR` contains PNGs, training downloads the [House-GAN++ reader](https://github.com/sepidsh/Housegan-data-reader/tree/ff0046ea3c2cc25876f536879ce662c07f71928c), converts the images to JSON and writes a numerically ordered manifest. Rejected plans go into `failed_rplan_json/`. Set `JOBS` to change the default of eight conversion workers.
4. **Training archive.** Training reuses `outputs/rplan_source.zip` or downloads [rplan_source.zip](https://drive.google.com/file/d/111A78HIaLHFDyjnTNaKe126cUmI9twuY/view?usp=sharing) (57 MiB) from `RPLAN_SOURCE_URL`. It verifies the SHA-256 before extracting the original `list.txt` and 76,304 plans in `rplan_json/` into `RPLAN_PROCESSED_DIR`. Clear `RPLAN_SOURCE_URL` to disable the download.

Each run writes `config.py`, effective settings in `log.txt`, `progress.csv`, TensorBoard events and checkpoints to `experiments/rplan_1k/openai_*/`. Training saves at step 0 and every 5,000 steps by default. A bounded run also saves at the end if needed. See [Use your own checkpoints](#use-your-own-checkpoints) for inference and evaluation.

### Training settings and reproduction limits

- **Batch size.** The bundle adjustment layer accepts batch sizes 1 through 8 or multiples of 8. Training drops incomplete final batches. The [paper supplement, section 1](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Li_BADGR_Bundle_Adjustment_CVPR_2025_supplemental.pdf#page=1) reports a 55 GB peak with `TRAIN_BATCH_SIZE = 48`. The learning rate decays by step, so smaller batches see fewer examples before each decay.
- **Rendering.** The [training loop](../badgr/guided_diffusion/train_util.py) calls `CudaRendererWithNoise.render_noisy_batch` before each forward pass. Leave `SIM_NOISE_RATIO = 0.0` because the optional wall movement code omits the camera height argument. Set `SIM_ENABLE_RENDER_DROPOUT = True` to enable the supplement’s panorama masking. It is off by default. The transformer’s internal dropout remains at 0.1.
- **Sampling.** The [original sampler](../badgr/guided_diffusion/resample.py) draws from 20 timesteps but checks the warmup history for all 1,000 before enabling adaptive weights. Sampling therefore stays uniform over the 20 selected timesteps.

## FloorPlan60K

Training requires access to the processed FloorPlan60K data. The original loader calls this dataset `zillow`. The default batch size is 1.

```bash
python scripts/train.py --config model_configs/config_floorplan60k_1k.py
```

Set `ZILLOW_PROCESSED_DIR` to a directory containing either of these layouts.

- **Prepared cache** includes `zillow_train_8_v2_300.pk` and `zillow_train_8_v2_300.npz`. The loader also uses `zillow_train_8_v2_300_panos.npz` and `zillow_skip_ids.json` when present. Keep the matching `zillow_train_8_v2/` directory to reuse the extracted arrays. First extraction needs about 43 GiB of free disk space for the original training set.
- **Cleaned plans** include `clean/*.pk` and `all_v2_300.txt`. Each line contains a pickle filename and floor ID separated by a comma. The first run builds the cache. Use a fresh writable directory when changing the list. Only use trusted pickle files.

Some legacy caches contain more scales than retained floor plans. The loader warns and preserves the original indexing for those caches. To align scales with retained plans, rebuild in a fresh directory using the cleaned plans and manifest.

For a one-step check, copy `model_configs/config_floorplan60k_1k.py` to `config_floorplan60k_check.py` and set `TRAIN_MAX_STEPS = 1` in the copy. Run `python scripts/train.py --config config_floorplan60k_check.py`. Check for finite `loss` and `grad_norm` in `progress.csv` and `model000000.pt`, `ema_0.9999_000000.pt` and `opt000000.pt` in the printed run directory.

The first camera stays fixed. If a logging interval contains only single-camera floors, `mse_dec_pano` is blank because there are no other camera positions to score.

## Use your own checkpoints

Use the same config for all three commands when training RPLAN. [Check RPLAN access and data paths](#get-rplan) first. Training prepares the files automatically and runs until stopped unless you set `TRAIN_MAX_STEPS`. Wait for a checkpoint before running inference.

```bash
python scripts/train.py --config model_configs/config_rplan_1k.py
python scripts/infer.py --config model_configs/config_rplan_1k.py
python scripts/eval.py --config model_configs/config_rplan_1k.py
```

With `WEIGHT_PATH = None`, inference finds the latest saved EMA under `experiments/<config name>/openai_*/`. It checks for the matching optimizer file to avoid reading an EMA while training is writing it. To pin a specific checkpoint or load a standalone EMA, set `WEIGHT_PATH` to its path in the config. Use `config_rplan_1k.py` for locally trained RPLAN checkpoints because the released model has fewer vertex and camera slots.

For FloorPlan60K, use [config_floorplan60k_1k.py](../model_configs/config_floorplan60k_1k.py) for both released and locally trained models. Add `--local` to inference and evaluation to keep your results separate from the released ZInD results.

```bash
python scripts/train.py --config model_configs/config_floorplan60k_1k.py
python scripts/infer.py --config model_configs/config_floorplan60k_1k.py --local
python scripts/eval.py --config model_configs/config_floorplan60k_1k.py --local
```

`--local` uses the latest saved EMA under `experiments/floorplan60k_1k/openai_*/`. To use a specific checkpoint, including one from an older `experiments/floorplan60k_local/` run, pass `--local path/to/checkpoint.pt` to inference. Evaluation only needs `--local`. It reads `zind_local_predictions/` and writes `zind_local_scores.json`. This option applies to `TEST_MODE = "badgr"`.
