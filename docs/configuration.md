# BADGR configuration

[Training](../scripts/train.py), [inference](../scripts/infer.py) and [evaluation](../scripts/eval.py) all take `--config path/to/config_name.py`. Each file in [model_configs](../model_configs/) is self-contained. Copy one and edit the values in place. Use one `NAME = value` assignment per setting. The loader reads Python literals such as quoted strings, numbers, lists, `True`, `False` and `None`. It rejects imports, function calls and duplicate settings.

The run name drops the `config_` prefix and `.py` extension. For example, `config_rplan_1k.py` uses `experiments/rplan_1k/`. Give a copy a new name to keep its training runs separate.

Training and inference use one [`BADGRTransformer`](../badgr/model/transformer.py). Choose the config that matches your checkpoint. Its `MODEL_VARIANT` selects how the model uses bundle adjustment (BA).

| Config | Variant | Training | Inference and evaluation | Default predictions under `outputs/benchmark/` |
| --- | --- | --- | --- | --- |
| [config_rplan_512.py](../model_configs/config_rplan_512.py) | `manh` | — | Released RPLAN 125k | `rplan_predictions/` |
| [config_rplan_1k.py](../model_configs/config_rplan_1k.py) | `atlanta` | RPLAN | Local RPLAN EMA | `rplan_1k_predictions/` |
| [config_floorplan60k_1k.py](../model_configs/config_floorplan60k_1k.py) | `atlanta` | FloorPlan60K | Released ZInD model by default, local EMA with `--local` | `zind_predictions/` or `zind_local_predictions/` |

The Manhattan variant (`manh`) embeds BA updates directly. The Atlanta variant (`atlanta`) encodes wall directions and combines BA updates with observation statistics. Both use `MODEL_MANH_EDGES = True` to share coordinates along aligned walls. The separate `TEST_MODE` setting controls whether inference runs BA.

## Try one floor on CPU

Change these three settings under **Inference** in a copy of the config.

```python
TEST_DEVICE = "cpu"
TEST_BATCH = 1
TEST_LIMIT = 1
```

Limited runs write to a directory ending in `_smoke`. Restore `TEST_LIMIT = None` and run all floors before evaluation.

## CVPR previews

The demo, inference, evaluation and training use the same [preview functions](../badgr/visualization/preview.py). Each PNG compares layouts at the same scale. Black lines mark walls, pale yellow fills mark doors and red dots mark camera positions.

| Command | Comparison | PNG location |
| --- | --- | --- |
| ZInD with `--demo` | [Tour 0629, floor 2](demo.png) with 10 panoramas | `zind_predictions_demo/demo.png` under `outputs/benchmark/` |
| RPLAN with `--demo` | Synthetic apartment with 15 cameras | `rplan_predictions_demo/demo.png` under `outputs/benchmark/` |
| Inference | Initial and refined | `previews/<floor>.png` in the predictions directory |
| Evaluation | Prediction or initial layout and ground truth | `<report name>_previews/<floor>.png` beside the JSON report, e.g. `rplan_scores_previews/1.png` |
| Training | Noisy input, denoised estimate and ground truth | `previews/step_<step>.png` in the training run directory |

Both [demos](../README.md#demo) compare the initial, refined and reference layouts. Each saves the predicted coordinates in `demo.npy` beside the PNG. Demo results stay separate from the benchmark scores.

**ZInD** uses [precomputed observations from floor 0629_2bd0f0bd0a](../badgr/data/zind/demo_0629.npz), one panorama per complete room. The saved CoVisPose+ initialization used reference assistance and includes fixed XY offsets drawn with a 14 cm standard deviation per axis for each polygon and each camera after the first. The demo uses the [ZInD scoring procedure](benchmarks.md#coverage-and-evaluation) to report mean camera translation and visible wall errors in centimeters.

**RPLAN** simulates panoramas before perturbing the apartment. The fixed draw uses standard deviations of 50 cm along each wall normal, 25 cm per axis for door frames and 65 cm per axis for cameras after the first. The preview reports mean XY distances to the reference across all 15 cameras and 48 room corners, excluding door frames. It keeps the first camera fixed and skips benchmark alignment.

By default, inference and evaluation preview the first floor. Set `TEST_PREVIEW_COUNT` to the number of floors to draw. Training previews the first example on rank zero at step 0 and every 1,000 steps using the current forward pass. Set `TRAIN_PREVIEW_INTERVAL` to change the interval. Set either option to `0` to disable those previews. The demo always saves its PNG.

## Local paths

Write paths as quoted strings. Relative paths start at the repository root. To use custom files, edit `WEIGHT_PATH`, `TEST_INPUTS`, `TEST_PREDICTIONS`, `TEST_SOURCE` or `TEST_EXCLUDE` directly. Absolute paths always point to the specified location.

You can move the default storage directories across all configs by exporting variables or editing [`.env`](../.env). For example, `BADGR_CHECKPOINTS` redirects paths under `ckpts/`, `BADGR_BENCHMARK` redirects `outputs/benchmark/` and `BADGR_REFERENCES` redirects `references/`. The training scripts use `RPLAN_PROCESSED_DIR`, `ZILLOW_PROCESSED_DIR` and `BADGR_EXPERIMENTS` for the corresponding directories.

## Installation notes

Follow the [installation instructions](../README.md#installation) for a new environment. [`install.sh`](../install.sh) installs [requirements.txt](../requirements.txt), then builds pinned revisions of [BADGR’s Theseus fork](https://github.com/yuguang-li/theseus-ai) and [torchinterp1d](https://github.com/aliutkus/torchinterp1d) directly from Git. The fork provides the `post_delta_fn` callback and dense solver changes used by bundle adjustment. Both packages install into the active Python environment.

**Upgrading an existing installation?** Activate your environment and run `bash install.sh` once. This replaces the editable installs and leaves any old checkouts in `submodules/` untouched. BADGR no longer uses those directories.

If you already installed the current requirements, run `bash install.sh --rebuild` to rebuild just the two Git packages. Use this after moving a CPU installation to a GPU host.

To check the installation, run either [demo](../README.md#demo). Check that the command prints the initial and refined errors and saves the [preview and coordinates](#cvpr-previews).

## Code layout

| Task | Where to look |
| --- | --- |
| Load settings and resolve file locations | [Config reader](../badgr/config_loader.py) and [paths](../badgr/utils/paths.py) |
| Read and validate released inputs or load cached training arrays | [Floor plan I/O](../badgr/data/floorplan_io.py) |
| Prepare and load RPLAN | [Preprocessing](../badgr/data/rplan/preprocessing.py) and [dataset](../badgr/data/rplan/dataset.py) |
| Prepare and load FloorPlan60K | [Preprocessing](../badgr/data/floorplan60k/preprocessing.py) and [dataset](../badgr/data/floorplan60k/dataset.py) |
| Label rooms and build connectivity for FloorPlan60K and ZInD | [Room preprocessing](../badgr/data/room_preprocessing.py) |
| Encode vertices, camera slots and attention masks | [Layout encoding](../badgr/data/layout_encoding.py) |
| Build walls, cut doorways and connect rooms | [Room polygons](../badgr/geometry/rooms.py), [doors](../badgr/geometry/doors.py), [walls](../badgr/geometry/walls.py) and [wall topology](../badgr/geometry/wall_topology.py) |
| Convert between floor, camera and panorama coordinates | [Primitives](../badgr/geometry/primitives.py), [coordinate transforms](../badgr/geometry/transforms.py) and [panorama projections](../badgr/geometry/panorama.py) |
| Assemble an initial layout from original ZInD observations | [ZInD loader and initialization](../badgr/data/zind/) |
| Prepare training scenes on the CPU | [Camera pose sampling](../badgr/simulation/pose_sampling.py) and [scene preparation](../badgr/simulation/scene.py) |
| Render and augment panorama batches during training | [Renderer](../badgr/simulation/renderer.py) and [augmentation](../badgr/data/augmentation.py) |
| Refine a floor plan | [Model inputs](../badgr/model/inputs.py), [inference](../badgr/inference.py) and [planar bundle adjustment](../badgr/planar_ba/) |
| Score predictions and inspect results | [Evaluation](../badgr/evaluation/) and [visualization](../badgr/visualization/) |
