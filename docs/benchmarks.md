# BADGR benchmarks

Follow the [README](../README.md#infer) to run inference and evaluation. The settings below control which predictions and references the scorer uses.

## Inference settings

The [downloader](../badgr/utils/download.py) checks the SHA-256 of each [released file](../README.md#benchmark-files) before use. To override the input links, set `ZIND_BENCHMARK_URL` or `RPLAN_BENCHMARK_URL` in [`.env`](../.env) to a direct HTTPS URL, Google Drive share link or file ID.

For exact comparisons, keep the default batch sizes of 4 on ZInD and 8 on RPLAN. Changing the batch size can affect numerical precision. Only BADGR on ZInD adds a seeded perturbation at diffusion index 10. The default seed is zero.

### Switching inference modes

Set `TEST_MODE` in the config. Inference and evaluation use the same mode to select predictions and a matching report. Plain diffusion requires a separately trained checkpoint in `TEST_PLAIN_WEIGHTS`.

| Mode | What runs | Default ZInD checkpoint in `ckpts/` |
| --- | --- | --- |
| `badgr` (default) | 20 diffusion steps with BA conditioning | `fp60k_1k_ema.pt` |
| `ba-only` | One bundle adjustment solve, up to 100 iterations | None |
| `no-ba` | 20 diffusion steps using just the layout and camera poses | `fp60k_1k_plain_ema.pt` |

## Evaluation settings

### Scoring references

Both datasets use [zind_rplan_evaluation_ground_truth.zip](https://drive.google.com/file/d/1r2JPG8Oz3YfQAZTwUixKW-A6NXC2X8An/view?usp=sharing) for scoring. It contains reference floor plans and camera positions for 274 ZInD floors and 999 RPLAN plans, plus the ZInD exclusion list. The inference ZIPs exclude ground truth. Inference skips the scoring download.

The scorer downloads the ZIP from `BADGR_SCORING_URL` in [`.env`](../.env). You can also place the ZIP in `BADGR_REFERENCES` (default `references/`). The scorer verifies the ZIP and reads it directly. Use a trusted source because the references contain pickles.

The scorer also accepts existing extracted references. These take precedence over the ZIP for the corresponding dataset.

```text
references/
  zind/*.pk
  rplan/*.pk
  zind_eval_invalid.txt
```

### Scoring options

By default the [scorer](../scripts/eval.py) checks the floor IDs, starting vertices and camera positions against the benchmark. It scores the predictions in `outputs/benchmark/<dataset>_predictions/` and writes `outputs/benchmark/<dataset>_scores.json`. The `summary.selected` section accounts for scoring exclusions. The `floors` section records each result or alignment failure.

If you used [a local checkpoint](training.md#use-your-own-checkpoints) with `infer.py --local`, pass `--local` to `eval.py` without the checkpoint path.

Each config lists its scoring settings under **Evaluation**. The ZInD config applies the benchmark exclusion list.

- Set `TEST_INITIAL = True` to check the starting geometry without predictions or a checkpoint. The report ends in `_initial_scores.json`.
- Changing the [inference mode](#switching-inference-modes) selects the corresponding predictions and score file automatically. For example, `TEST_MODE = "ba-only"` uses `zind_predictions_ba-only/` and `zind_ba-only_scores.json` on ZInD.
- Set `TEST_WORKERS = 1` to score in one process.
- RPLAN includes front doors to match Table 2's edge count. Set `TEST_INCLUDE_FRONT_DOOR = False` to use the original wall mask.

## Results

These runs target two panoramas per room, as in Tables 1 and 2 of the [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_BADGR_Bundle_Adjustment_Diffusion_Conditioned_by_Gradients_for_Wide-Baseline_Floor_CVPR_2025_paper.pdf#page=7). The [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Li_BADGR_Bundle_Adjustment_CVPR_2025_supplemental.pdf) describes the 20-step inference schedule and the initialization procedure.

The [fixed-input benchmark](#fixed-input-benchmark) measures how much BADGR improves a supplied scene. Compare each run with the starting geometry from the same archive. The [coverage and evaluation notes](#coverage-and-evaluation) explain the exclusions, wall filters and per-floor metrics.

### ZInD results

These results measure refinement of an assisted CoVisPose+ initialization. The initialization code can check camera pairs against reference poses and fall back to annotations. The [input audit](#what-the-zip-audit-establishes) could not establish how often that happened.

Distances are in centimeters. Counts give pose floors and visible-wall floors. Rotation is the mean absolute error in degrees. Each row uses the same floor exclusions except where marked.

| Run | Floors | Rotation | Translation mean | Median | SD | Wall mean | Median | SD | P90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Table 1 BADGR | — | 0.26 | 10.7 | 8.9 | 6.0 | 6.4 | 4.4 | 5.9 | 13.9 |
| Initial CoVisPose+ | 270 / 268 | 0.258 | 18.24 | 14.82 | 10.69 | 10.888 | 6.863 | 9.717 | 24.528 |
| Fresh, checked inputs | 270 / 268 | 0.258 | 10.83 | 8.79 | 6.58 | 6.469 | 4.262 | 6.057 | 13.805 |
| Fresh, checked, all floors | 274 / 272 | 0.302 | 10.94 | 8.89 | 6.69 | 6.594 | 4.314 | 6.298 | 14.077 |
| Fresh, checked, public JSON cap | 246 / 244 | 0.265 | 10.67 | 8.68 | 6.51 | 6.456 | 4.262 | 6.037 | 13.762 |

The checked run reduced mean translation error from 18.24 to 10.83 cm and mean visible-wall error from 10.888 to 6.469 cm. Table 1 reports 10.7 cm and 6.4 cm. The checked rotation median is 0.019° versus 0.19° in Table 1, and its standard deviation is 0.298° versus 0.30°. The translation SD also exceeds the paper's.

All 274 floors completed inference with no alignment failures.

### RPLAN results

Distances are percentages. The runs on the released inputs cover 999 eight-room plans from the available evaluation subset. Each pair of checkpoint rows scores the same predictions with two wall filters. The current config includes front doors.

| Run | Edges | Translation mean | Median | SD | P90 | Wall mean | Median | SD | P90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Table 2 BADGR | 46.7 | 0.34 | 0.23 | 0.17 | 0.54 | 0.27 | 0.13 | 0.33 | 0.47 |
| Initial, including front doors | 46.72 | 3.213 | 2.931 | 1.589 | 5.198 | 1.699 | 1.447 | 1.250 | 3.425 |
| Fresh 540k, excluding front doors | 42.72 | 0.943 | 0.441 | 0.567 | 1.445 | 0.322 | 0.180 | 0.284 | 0.619 |
| Fresh 540k, including front doors | 46.72 | 0.943 | 0.441 | 0.567 | 1.445 | 0.362 | 0.192 | 0.367 | 0.676 |
| Fresh 125k, excluding front doors | 42.72 | 0.332 | 0.226 | 0.166 | 0.528 | 0.204 | 0.119 | 0.184 | 0.401 |
| Fresh 125k, including front doors | 46.72 | 0.332 | 0.226 | 0.166 | 0.528 | 0.264 | 0.130 | 0.311 | 0.469 |

The default 125k checkpoint gives the closest match to Table 2. A full run from `rplan_d2_v2.zip` at batch size 8 reproduced both 125k rows to the precision shown, with no alignment failures. The [earlier 540k checkpoint](#reproduce-the-540k-rplan-run) produces larger translation errors.

## Fixed-input benchmark

Each ZIP fixes the floor set, camera selection, observations, wall correspondences and initial geometry. Use the same archive, exclusions and scoring settings across methods.

### Home packages and test sets

BADGR runs on each floor independently. Scores are aggregated by floor. The table describes the **available d2 inputs** before scoring exclusions.

| Input archive | Home ID | Homes or plans | Floors | Panoramas |
| --- | --- | ---: | ---: | ---: |
| `zind_d2_v2.zip` | Four-digit ZInD tour ID | 147 | 274 | 4,367 |
| `rplan_d2_v2.zip` | Archive index 1 through 999 | 999 | 999 | 14,985 |

All 147 ZInD IDs occur in the test partition of the local `zind_partition.json`. None occur in train or validation. The partition lists 158 test tours. Of the packaged tours, 49 have one floor, 70 have two, 27 have three and one has four. The reported ZInD run scores 270 floors for pose and 268 for visible walls. RPLAN covers the available eight-room evaluation subset. Each archive index identifies one plan within this release. The compact files do not preserve a mapping to the entire 19,000-plan test set in Section 8.2.

Each `badgr-homes-v2` ZIP contains `test.json` and `homes/<home_id>.npz`. A standalone copy of the manifest sits alongside the ZIP. It lists the dataset, split, density setting, initialization type, normalized coordinate convention, panorama shape, home IDs and file checksums. Each floor has an `id`, `num_cameras`, `num_vertices`, `num_polygons` and `seed_offset`. The NPZ keys are `<floor_id>/<field>`. For example, `homes/0028.npz` has three floors and `0028_2efe3d8a79/camera_translations_init` holds the first floor's initial camera coordinates. Each floor contains exactly the [eleven v2 arrays](#v2-floor-arrays). The reader uses `allow_pickle=False`.

The loader also accepts v1 ZIPs and extracted home directories. It converts v1 floors to the same eleven arrays on read, preserving camera order and per-floor seed offsets.

The d2 camera draw is fixed. It follows the original processed room groups, with a 30-camera cap on ZInD and 15 on RPLAN. The [coverage check](#coverage-and-evaluation) reports differences from public ZInD partial rooms. The compact data lacks a full candidate camera pool, original panorama IDs and room membership for resampling. A new density experiment would need those inputs plus a procedure for producing the initialization for the selected views. Dropping rows from a scene already fitted to more views could retain information from omitted cameras.

### What the inputs represent

ZInD uses CoVisPose+ and human-assisted layout assembly. CoVisPose predicts pairwise poses, co-visibility, correspondences, floor boundaries and corners. Global wall identities are constructed during assembly. The paper allows an annotator to supply connectivity and rough missing corners. It also describes fitting visible walls for the selected views while retaining the all-view coarse initialization elsewhere. This audit starts at the assembled scene and cannot certify the upstream predictions as independent of ground truth.

RPLAN uses simulated cameras and rendered boundaries as in Section 8.2. The archive stores a single draw of the perturbations applied to the reference geometry. The sampler never redraws this noise. The 999 stored examples have a measured standard deviation of 0.03302 for non-anchor camera coordinates and 0.03306 for free wall coordinates. The first camera stays fixed. A point-in-polygon check of all 14,985 reference camera centers found exactly one containing non-door polygon each. On all 999 floors seven rooms had two views and the eighth had one, consistent with the 15-camera limit. There is no CoVisPose stage for RPLAN.

### V2 floor arrays

V, R and P denote active vertices, polygons and cameras. Coordinates and camera heights use the same normalized floor frame. The [floor plan reader](../badgr/data/floorplan_io.py) checks each home against the manifest and validates the floor arrays. The [model input adapter](../badgr/model/inputs.py) builds padding, model features, attention masks, edge connections and coordinate sharing rules from these arrays.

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

Inference, scoring and previews use these field names directly. The model input adapter assigns one-based polygon IDs in row order and joins camera translations and rotations only for bundle adjustment. The [v1 reader](../badgr/data/legacy_floors.py) rejects polygon IDs that do not run consecutively from 1, since renumbering them would change the model's identity embeddings.

The paper does not require a second per-column semantic-class predictor. The legacy `label` triplet contains polygon, local edge and global edge IDs. The inference script uses the last component. The BA layer receives boundary rows, assignments and a validity mask. The renderer and per-pair prediction caches are unnecessary once the scene is assembled.

### What the ZIP audit establishes

The v2 ZIPs contain only `test.json` and numeric home archives. All 1,273 floors have exactly the eleven arrays above. There are no separate reference poses, target layouts, scoring visibility flags, trajectories or errors. This check concerns the stored fields. The provenance of the supplied geometry matters independently.

Use the supplied `valid_mask` and directed wall angles. Testing only whether a column has a wall assignment would include columns excluded from bundle adjustment. Deriving angles from the noisy vertices can reverse the wall direction.

**Fairness.** The [paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_BADGR_Bundle_Adjustment_Diffusion_Conditioned_by_Gradients_for_Wide-Baseline_Floor_CVPR_2025_paper.pdf) assumes known relative camera heights, fixed wall angles and supplied connectivity. The entity encoder uses room type and identity. The [ZInD loader](../badgr/data/zind/dataset.py) can derive room types from annotated text and connectivity from annotated polygons. The [pose initializer](../badgr/data/zind/covisibility.py) checks proposed pairs against reference translations and rotations. It also uses reference anchors and has fallbacks for missed estimates. Filtering by reference error can preferentially discard difficult matches. Freezing the inputs preserves any such advantage.

Comparing the ZIPs to the separate scoring references, 272 of 274 ZInD floors have exactly one camera matching the reference in both XY and heading within 10⁻⁸. The other two have none. This pattern is consistent with a coordinate anchor. It cannot establish how often pair filtering or fallbacks occurred. Of 34,422 initial vertices, 134 also match reference XY, including 121 on door, window or opening polygons. RPLAN fixes the first camera and all headings as part of simulation. All other RPLAN camera centers differ from their targets.

For a paired refinement comparison, hold the ZIP, metric, exclusions and reported failure counts fixed across methods. Disclose method-specific noise. A claim of unassisted reconstruction from imagery would require a separate ZInD initialization run without reference-based pair selection or geometry fallbacks. The original room grouping also matters for interpreting the density setting, as discussed in [coverage](#coverage-and-evaluation).

### Coverage and evaluation

The local ZInD list contains 281 floor IDs. Six belong to tours at or above the loader's 1538 cutoff and one further floor, `1494_ccaa5120f0`, lacks a prediction. This leaves 274 of the 275 floors described in the supplement. The four matching entries in the local exclusion list are `0189_c466161cc7`, `1207_295562df4f`, `1388_762d9993b3` and `1490_dcbf75bd15`. Two more floors have no visible walls for scoring. The JSON reports both the unfiltered and filtered populations.

The processed sampler partitions include interior doors and openings. All 274 floors satisfy the cap with 1,291 one-camera groups and 1,538 two-camera groups. Public ZInD JSON partial-room IDs group some cameras differently. Using those IDs, 24 floors exceed the cap. The scorer also reports the remaining 246 eligible floors when supplied with the JSON root.

RPLAN has 999 stored d2 results, numbered 1 through 999, against 19,000 test plans in the paper. The sets of 1,000 inference-only files in `additional.zip` contain different camera draws and initializations. They are kept separate. The sample script uses the small eight-room evaluation split. The original ZInD script selects a specific floor and a hard-coded list of cameras. Neither script is the entry point for this check.

Scoring uses [compute_camera_and_floorplan_errors](../badgr/evaluation/metrics.py) and its seeded RANSAC alignment. It estimates pose and layout alignments separately and applies the translation component. Wall error is the absolute projection of the midpoint displacement onto the predicted normal. ZInD uses `is_row_gt == 0` for visible edges. RPLAN has no visibility flag and all eligible edges are scored. Scale factors follow the experiment evaluator, 100 × floor scale for ZInD centimeters and 100 / 1.6 for RPLAN percentages. Means, standard deviations and 90th percentiles are averaged across floors. The median is the median of per-floor medians. Empty visible-wall sets do not contribute to the wall statistics.

The original wall mask excludes classes 11 through 14. Keeping class 11 (front doors) on RPLAN changes 42.72 edges per floor to 46.72 and gives 1.699% initial wall error. This matches the wall count and starting error in Table 2. The paper does not specify this class filter, so both versions are reported. The ZInD evaluator counts 55.64 edges and 15.95 cameras per selected floor, versus 65.9 and 16.0 in Table 1. The ZInD wall-count discrepancy is unresolved.

### Checkpoint downloads and checksums

| Checkpoint | SHA-256 |
| --- | --- |
| [FloorPlan60K 361k](https://drive.google.com/file/d/1OZ_2_e4EDK3N_M0IaHpILWSfiBpELzRO/view) (ZInD), `fp60k_1k_ema.pt` | `7cf2fb71e7f06cdc8e86f317825fd101f414178e142a165ac93988947391d142` |
| [RPLAN 125k](https://drive.google.com/file/d/1AxTHxnsM3ji6wyO_ONcWmTdGdJ6tiSqd/view?usp=drive_link) (default), `rplan_ema_125k.pt` | `00f17438dbcee6b5e39fb89aceb0bc270311816cc575895de77a10f216a2b2ba` |
| [RPLAN 540k](https://drive.google.com/file/d/1S2QjZkWhX-siVg5q4nY2spsl1FUYfIUo/view) (earlier release), `rplan_512_ema.pt` | `83995c28d9ad620affa908e8dc1faf8f2b4f3ceaf705eec3fde0398ec69fc2f8` |

Both released RPLAN checkpoints have width 1024 in the time and conditioning layers. Section 8.2 reports D = 512. The published RPLAN config uses 100 vertex and 15 camera slots. The local 1K training config and the ZInD model use 300 and 30.

### Reproduce the 540k RPLAN run

To reproduce the [540k results](#rplan-results), download the [540k checkpoint](#checkpoint-downloads-and-checksums) to `ckpts/rplan_512_ema.pt`. Copy `model_configs/config_rplan_512.py` to `config_rplan_540k.py` and edit these three settings in the copy. Pass `--config config_rplan_540k.py` to both `scripts/infer.py` and `scripts/eval.py`.

```python
WEIGHT_PATH = "ckpts/rplan_512_ema.pt"
TEST_BATCH = 16
TEST_PREDICTIONS = "outputs/benchmark/rplan_540k_predictions"
```
