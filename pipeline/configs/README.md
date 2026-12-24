# Pipeline configuration

Everything the pipeline used to have typed into notebook cells now lives in an
INI file. `example.ini` is the committed template; it carries neutral
placeholder paths and is not meant to run as-is.

## Making your own config

```bash
cd pipeline
cp configs/example.ini configs/my-run.ini
$EDITOR configs/my-run.ini            # at minimum set data_root and images_subpath
export DT4AG_CONFIG=$PWD/configs/my-run.ini
python dt4ag_config.py                # validate and print the resolved values
```

Or let `copy_config.py` do the copy, optionally changing keys on the way. It
copies `example.ini` (or `--source`), never overwrites an existing file, and
never edits the source:

```bash
python copy_config.py --destination-dir <data_root>/configs --name-prefix my-run \
    --set paths.data_root=<data_root> --set train.max_num_iterations=10000
```

`--set SECTION.KEY=VALUE` may repeat. It changes a key in the source, or adds a
key the source lacks if the loader knows it (under its section, created if
absent); other keys are refused, as is a value containing ` #` or ` ;`, which the
loader would read as a comment. `--name my-run.ini` fixes the file name (and fails if it exists);
`--name-prefix my-run` picks `my-run.ini`, then `my-run-2.ini`, and so on. It
prints the path it wrote. It checks syntax only; the validation command above
and a `--dry-run` are the full check.

The last command prints every resolved path and setting, or exits non-zero with
a `CONFIG ERROR:` line naming the offending key and file. Run it before you
start a reconstruction; it is much cheaper than finding out at cell 39.

Your own configs are yours, and **git already ignores them**. `.gitignore`
carries `pipeline/configs/*.ini` with `!pipeline/configs/example.ini` as the
single exception, so a new config is untracked the moment you create it and
there is nothing to add by hand. That is deliberate: this repository is public
and real configs contain absolute paths and dataset names.

(Until 2026-08-21 this paragraph told you to add your config to `.gitignore`
yourself, which had been unnecessary since the blanket rule was written.)

## Archive your configs, because editing one destroys a record

The consequence of keeping configs out of git is that **nothing versions them**.
`run-log.csv` records which config file produced each run, in its `config_file`
column, but not what that file contained, so editing a config silently rewrites
the only account of how every earlier run using it was set up.

That is not hypothetical. On 2026-08-21 the five `tomato-2512*.ini` configs went
from `max_num_iterations = 10000` to `30000`, and the settings behind the
2026-08-18 runs survive now only in the per-run `config.yml` nerfstudio wrote.

**The pipeline now handles this for every invocation it executes.** Each one writes
`<data_root>/configs/runs/<run-id>_<yymmdd-HHMMSS>.ini`: this config file verbatim,
plus a `[run-record]` section holding what only resolves at run time, including the
pipeline's git commit, the stages that ran, the eval mode, checkpoint settings
(`save_only_latest_checkpoint`, and `checkpoint_interval` as the number the export
stage used, with `checkpoint_interval_setting = auto` when it was resolved from
`auto` and `explicit` when the file gave a number), and the installed Nerfstudio version whenever a Nerfstudio stage is selected.
That same version appears in `run-log.csv`'s `nerfstudio_version` column and the
invocation log. It is read from package metadata in the Python environment
running the pipeline, not inferred from `uv.lock`; if metadata is unavailable,
the record says `unknown`. A COLMAP-only invocation leaves the CSV field blank
and omits it from `[run-record]`. When an older CSV is widened, its previous
rows remain blank; versions are not inferred retroactively. `[run-record]` is
an unknown section, so the loader ignores it and the archived file is still a
runnable config:

```bash
uv run python pipeline/run_pipeline.py --config <data_root>/configs/runs/<run-id>_<yymmdd-HHMMSS>.ini
```

**The name carries the moment because one run id can be trained more than once.**
Training twice on one COLMAP workspace (an `eval_mode = all` run and a held-out
run, which must share their camera poses) reuses the run id, and until 2026-10-05
the archive was named for the bare run id, so the second training overwrote the
first one's record. Nothing is ever overwritten now, and a timestamp cannot clash
across two machines the way a counter would. Files written before then keep their
bare `<run-id>.ini` names and are still valid records.

That reproduces the configuration, though it derives a NEW run id unless you
pin `[run] date` and `run_count` to the values the record carries.

Like the run log's row, the frozen config states INTENT: it is written before
the stages run, so a file there means a run started with those settings and
never that it finished.

For configs you have edited but not yet run, nothing captures them, so keep a
hand-refreshed copy beside the run log as well:

```bash
cp -p pipeline/configs/*.ini pipeline/configs/README.md <data_root>/configs/
```

`<data_root>/configs/ABOUT.md` describes the archive; `LAYOUT.md` lists it in
the data root structure.

### What `run-log.csv` records

One row per invocation that executes (a `--dry-run` writes none), written before
the stages run, so a row means a run started. The columns, in order
(`Dt4agConfig.append_run_log` in `pipeline/dt4ag_config.py` owns the list):
`timestamp`, `run_id`, `dataset`, `images_path`, `colmap_version`,
`nerfstudio_version`, `train_method`, `max_num_iterations`,
`downscale_factor` (`auto` when 0), `masks` (`used` or `none`), `mask_variant`,
`eval_mode` (the eval token, such as `evalall` or `evalfrac90`), `vis`,
`object_id` and `imaging_date` (from `capture.ini`, when present),
`config_file`, and `note` (what the loader accepted with reservations).

When a newer pipeline adds columns, an existing log with an older, narrower
header is rewritten in place under the new header, with blank cells in old rows
for values that were never captured, and the previous file is kept beside it as
`run-log.csv.bak`. A log whose header has columns this version does not know is
not rewritten: the row is appended under the existing header and fields that do
not fit are dropped. A log damaged by an interrupted write (NUL bytes) is
repaired by removing those bytes, with the original kept as
`run-log.csv.nul-{yyyymmdd-HHMMSS}` and a note in the new row.

**For a run that completed, the stronger record of TRAINING is
`outputs/<collection>/<capture>/<run-id>/splatfacto/<timestamp>/config.yml`**,
which the run itself wrote and which therefore cannot drift or overstate. The
frozen config covers the pipeline-level keys that file does not carry: input
paths, masking, COLMAP flags and export labels.

## Why INI

The pipeline environment is Python 3.10, where `tomllib` is not in the standard
library. INI via stdlib `configparser` needs no third-party dependency at all.
That is a deliberate choice, not an accident: do not swap it for YAML or TOML
without also accepting a new dependency in an environment that is already hard
to reproduce.

## How the pipeline finds a config

In order of precedence:

1. An explicit path passed to `load_config()`.
2. The `DT4AG_CONFIG` environment variable.
3. `configs/example.ini`, found by walking up from the working directory.

If none of those resolve, loading raises `ConfigError` rather than falling back
to defaults. Silent fallback is exactly the failure mode this refactor exists to
remove.

## Directory layout the config assumes

```
<data_root>/
  datasets/   INPUT photographs and masks     <- [dataset] images_subpath lives here
  derived/    composited masked images        <- written per capture, disposable
  colmap/     COLMAP workspaces               <- written per run
  outputs/    nerfstudio training outputs     <- written per run
  exports/    exported splats
  run-log.csv appended to on every run
```

`datasets/` is input and the pipeline never writes to it. The other four trees
are the pipeline's own and can all be rebuilt from `datasets/` plus a config
file. `pipeline/LAYOUT.md` is the specification, including the rule that makes a
directory a capture; this file only covers the keys.

The COLMAP workspace and the nerfstudio output directory for a run are both

```
<colmap_dir | outputs_dir>/<capture_rel>/<run_id>
```

so the capture's path is mirrored across all three trees and each run gets its
own leaf. Nothing is overwritten between runs. `capture_rel` is `images_subpath`
with a trailing `images` component dropped, since that component names a
directory inside the capture rather than the capture itself
(`Dt4agConfig.capture_rel`).

## Keys

### `[paths]`

| Key | Required | Default | Controls |
|---|---|---|---|
| `data_root` | yes | none | Root of the working data tree. Absolute, or relative to the config file. Must exist. Replaces the hardcoded `/media/alex/T5Red/DT-data/` and the implicit `Path.cwd().parent` the notebook actually relied on. |
| `datasets_dirname` | no | `datasets` | Name of the input-images directory under `data_root`. Must exist. |
| `colmap_dirname` | no | `colmap` | Name of the COLMAP workspace directory. Created on demand. |
| `outputs_dirname` | no | `outputs` | Name of the nerfstudio output directory. Created on demand. |
| `exports_dirname` | no | `exports` | Name of the top-level exports directory. |
| `derived_dirname` | no | `derived` | Name of the directory holding the pipeline's rebuildable intermediates, currently generated masks and the composited masked images. Created on demand, and safe to delete at any time. |

### `[dataset]`

| Key | Required | Default | Controls |
|---|---|---|---|
| `images_subpath` | yes | none | Path of the image directory, relative to `<data_root>/<datasets_dirname>`. Must exist. Must be relative; an absolute path is an error. Ends in `images` under the canonical layout. |
| `image_extensions` | no | empty | Which files under `images_subpath` are photographs, comma separated. Empty means every supported image type. |
| `mask_extensions` | no | empty | Which files are masks. Always kept out of SfM. Must be set when `use_masks = true` reads supplied masks: the loader refuses an empty value then, because no file would count as a mask. Masks the `mask` stage generates are always `.png` and do not need it. `example.ini` leaves it empty, which suits only an unmasked run, so set it to the extension your mask files carry (for example `png`) when you turn masking on. |
| `use_masks` | no | `false` | Composite each mask into its photograph's alpha channel as a pre-step. Every photograph must have a mask; a partial set is an error. |
| `mask_variant` | no | empty | Which of a capture's mask sets to read: empty for `<capture>/masks/`, `X` for `<capture>/masks_X/`. A single directory name, never a path (`/` and `..` are refused). Also keys the composite directory, so two variants never share composites. Recorded in the run log's `mask_variant` column and the archived per-run config. Requires the canonical layout; on a legacy capture it is refused rather than left inert. Set with `use_masks = false` it is accepted with a note in the run log. |
| `masked_images_parent_subpath` | no | `<derived_dirname>/masked` | The PARENT composites are written under; the pipeline appends `<mask_variant>/<capture_rel>` to it (the variant segment only when set). Relative values resolve against `data_root`, not the datasets directory. A path inside `datasets/` or the capture's images is refused, also when `..` or a symlink leads there, because that tree is input. Replaces `masked_images_subpath`, which named the composite directory itself; that key is refused when non-empty, since renaming it mechanically would move the composites. |

The configured `image_extensions` and `mask_extensions` must be disjoint.
`Dt4agConfig.load_config` refuses a suffix assigned to both, because a file
cannot be treated as both an SfM photograph and its separate mask.

**There is no key for where the masks are.** It is derived from the layout:
`<capture>/masks/` when `images_subpath` ends in `images`, mirroring it, and
beside each photograph otherwise. Both real arrangements follow from that one
rule, so a key stating it could only ever agree with the filesystem or be wrong.
The `mask_subpath` key that used to set it was retired in v0.2.0, and a config
still carrying it is refused rather than ignored.

`mask_variant` does not reopen that. It chooses BETWEEN sibling sets of the
canonical layout by name, and the name cannot leave the capture. When
`use_masks = true`, no variant is named and the capture holds more than one
`masks*` directory, the run is refused and the sets are listed, so which masks
a run used is never a guess. Generating a variant means passing samask's
`--masks` explicitly (`--masks <capture>/masks_X`): samask has no variant
concept and defaults to writing `masks/`.

This one key replaces the notebook's `subdir_a_id` through `subdir_d_id` and the
four substring-matching loops that resolved them, along with both escape
hatches: the commented-out `subdir_d = subdir_c` line for three-deep
hierarchies, and the `use_specified_folder_names` block. Any depth of nesting
now works, because the path is stated rather than searched for.

### `[run]`

| Key | Required | Default | Controls |
|---|---|---|---|
| `id_prefix` | no | `run` | First component of the run id. |
| `date` | no | empty | `yymmdd`. Empty means today's date. Set it to reproduce a past run id. |
| `run_count` | no | empty | Empty means auto-increment: one more than the highest counter already present for that date under this dataset's `colmap/` and `outputs/` directories. |
| `colmap_version` | no | empty | Empty means detect by running `colmap --version` (then the bare `colmap` banner). If detection fails and this is empty, loading raises rather than recording a fake version. |
| `log_file` | no | `run-log.csv` | CSV run log, appended to once per run. Relative paths resolve under `data_root`. |

Run ids are `<id_prefix>_<date>-<run_count>-<colmap_version>`, for example
`run_260807-01-312`.

### `[colmap]`

Feeds `colmap automatic_reconstructor`.

| Key | Required | Default | Controls |
|---|---|---|---|
| `data_type` | no | `auto` | `auto`, `individual` or `video`. `video` selects COLMAP's video matching mode for an already-extracted image sequence; it does not decode a movie. `auto` uses the legacy directory-name heuristic and cannot infer video under the canonical `images/` layout. |
| `single_camera` | no | `1` | `--single_camera`. |
| `single_camera_per_folder` | no | `1` | `--single_camera_per_folder`. |
| `dense` | no | `0` | `--dense`. Sparse only by default. |
| `extra_args` | no | empty | Passed verbatim after the generated flags. Only `automatic_reconstructor`'s own options, with COLMAP 3.12.0 names, are accepted: see `QUICKSTART.md`, "Which COLMAP options `extra_args` accepts". |
| `num_threads` | no | `auto` | COLMAP's thread count. `auto` chooses it just before the `colmap` stage from the memory available then: the smallest of Linux's `MemAvailable`, the room the stage's cgroup leaves (`[host] memory_high`, or a limit on the runner's own cgroup such as `wsl-guard.py --emulate-vm`) and, on WSL2, Windows' available RAM and commit headroom less 2 GiB each; about 1.1 GiB per thread for photographs extracted at 2400x1600, more for larger ones; never more than the usable CPUs. Below one thread the run refuses to start. A positive whole number is used as given; `all` is COLMAP's own default, one thread per CPU, whatever the memory. A `--num_threads` in `extra_args` always wins. Only the pipeline's `colmap` stage: with `[nerfstudio] skip_colmap = false`, `ns-process-data` runs COLMAP with its own settings. See `QUICKSTART.md`, "COLMAP threads and memory". |

### `[nerfstudio]`

Feeds `ns-process-data`.

| Key | Required | Default | Controls |
|---|---|---|---|
| `scene_type` | no | `images` | `images` or `video`. |
| `video_path` | conditional | empty | Required by the separate `scene_type = video` route. That route has not been verified end to end with this pipeline's existing COLMAP model; it is not the video-derived-frame workflow. |
| `skip_colmap` | no | `true` | Adds `--skip-colmap`, reusing the COLMAP reconstruction instead of re-running SfM. |
| `colmap_model_path` | no | `sparse/0` | `--colmap-model-path`. |

### `[train]`

Feeds `ns-train`.

| Key | Required | Default | Controls |
|---|---|---|---|
| `method` | no | `splatfacto` | The nerfstudio method name. |
| `max_num_iterations` | no | `30000` | `--max-num-iterations`. Must be positive. |
| `steps_per_save` | no | `5000` | `--steps-per-save`. A checkpoint every N steps, plus one at the final step. Must be positive. The default was 2500 before the next release; 5000 keeps six checkpoints in a 30,000-step run (with `save_only_latest_checkpoint = false`) and still holds the 15,000-step checkpoint that `checkpoint_interval = auto` then exports. nerfstudio's own default is 2000. |
| `save_only_latest_checkpoint` | no | `true` | `--save-only-latest-checkpoint`. `true` keeps only the newest checkpoint (one instead of six in a 30,000-step run) and, with `[export] checkpoint_interval = auto`, exports the final step only. `false` keeps every checkpoint, which is what lets you export an earlier step after the run: set it for a step study, and `auto` then exports every 15,000 steps. The default was `false` before the next release. |
| `eval_mode` | no | `fraction` | Which photographs train: `fraction` holds a share out for `ns-eval`, `interval` holds out every n-th, `all` trains on every photograph (and `ns-eval` then scores fit on photographs it trained on, not generalization). Passed as `nerfstudio-data --eval-mode`, always, so the training set is stated and not inherited. `filename` mode is not offered. |
| `train_split_fraction` | no | `0.9` | Share of photographs that train, when `eval_mode = fraction`. Must be above 0 and below 1: 1.0 holds nothing out and makes `ns-eval` crash, so use `eval_mode = all` for that. The run also refuses to start if the fraction would hold out 0 of the registered photographs. |
| `eval_interval` | no | `8` | Every n-th photograph is held out, when `eval_mode = interval`. At least 2. |
| `downscale_factor` | no | `0` | Training resolution as a power-of-two divisor of the source images. `0` lets nerfstudio choose by probing the downscale pyramid on disk, so the resolution is not a recorded input; `1` is native resolution; `2`, `4`, `8` and so on read `images_N/`, which must already exist. Anything else is refused. Pin it for any run that has to be reproducible; the effective value appears as `dsN` in the export filename. Use `4` for test runs (`pipeline/README.md`, "Settings for a test run"). |
| `vis` | no | `viewer` | nerfstudio `--vis`. `viewer` (default, nothing passed) computes no metric during training. `viewer+tensorboard` also writes TensorBoard event files (see below); `tensorboard` writes them without the viewer. Anything else is refused. `quit_on_train_completion = true` still ends a `viewer+tensorboard` run. Recorded in `run-log.csv` (`vis` column) and the archived config's `[run-record]`. |
| `use_scale_regularization` | no | `true` | `--pipeline.model.use-scale-regularization`. |
| `background_color` | no | `random` | `--pipeline.model.background-color`. |
| `quit_on_train_completion` | no | `false` | `--viewer.quit-on-train-completion`. |
| `max_log_size` | no | `0` | `--logging.local-writer.max-log-size`. |

#### Training-time logging (`vis = viewer+tensorboard`)

nerfstudio then evaluates during training and writes TensorBoard event files
(`events.out.tfevents.*`) directly into the run directory,
`{outputs}/{...}/{run-id}/splatfacto/{timestamp}/`, next to `config.yml`. Read them
with `tensorboard --logdir {that directory}`, or in Python with
`tensorboard.backend.event_processing.event_accumulator.EventAccumulator`. Tested
2026-10-05 on 24 photographs: `Train Metrics Dict/gaussian_count` and `psnr` every
10 steps; `Eval Images Metrics Dict (all images)/psnr`, `ssim`, `lpips`, `fps`
(the mean over every held-out image) every 1000 steps; plus a single-image eval
series every 100 steps (noisy, index 0 only) and loss, learning-rate, timing and
GPU-memory series.

Caveats: the total `Train Loss` tag read NaN throughout the test while training
progressed, so do not read that tag (`Train Loss Dict/main_loss` was not checked).
The logged eval is a mean with no standard deviation, so per-checkpoint `ns-eval`
is still needed when the spread matters. Under `eval_mode = all` the "all images"
series scores photographs the run trained on (fit, not generalization).

### `[export]`

Feeds `ns-export` and the optional point-cloud conversion.

| Key | Required | Default | Controls |
|---|---|---|---|
| `format` | no | `gaussian-splat` | The `ns-export` subcommand. |
| `checkpoint_interval` | no | `auto` | Export every checkpoint whose step is a multiple of this, plus the final one. `auto` is `0` (the final checkpoint only) when `[train] save_only_latest_checkpoint = true` and `DEFAULT_CHECKPOINT_INTERVAL` (`15,000`; `pipeline/dt4ag_config.py`) when it is `false`, which for the standard 30,000-step config exports step 15,000 and the final step; the dry run and the archived `[run-record]` show what it resolved to. `auto` with `false` needs a `steps_per_save` that divides 15,000. A number overrides it: `0` explicitly exports the final checkpoint only, and a nonzero number (`10000` exports 10,000, 20,000 and 30,000) must be a multiple of `[train] steps_per_save` (checkpoints exist only at those steps) and cannot be used with `save_only_latest_checkpoint = true`. The default was `15000` before the next release. Each export is about 20 seconds and 70 MB for a 300,000-gaussian scene. The point-cloud conversion (`export_3dgs`) runs for the final checkpoint only. |
| `env_label` | no | `env` | Free-text label baked into the export filename to record which environment produced it. Was the hardcoded `conda_env_name`. |
| `platform_label` | no | the running platform | Second label in the export filename. |
| `export_3dgs` | no | `false` | Whether to run the 3DGS-to-point-cloud conversion. Inflates file size by roughly 1000x. |
| `gauss_to_pc_script` | conditional | empty | Path to `gauss_to_pc.py`. Required when `export_3dgs = true`. |

**Editing a collection's base config re-runs every capture.** `run_collection.py`
compares the raw INI sections of the base config with those recorded for each
capture's earlier run (`run_pipeline.ini_sections`, `run_collection.why_incomplete`),
not the values they load to. Adding a key at the value it already defaults to, for
example `save_only_latest_checkpoint = false` to a config that relied on the old
default, or `checkpoint_interval = auto`, makes every capture report "settings
changed since that run" and run again, even when the effective values are
unchanged. Make such edits before a collection run, not between resumes of one.

Export filenames are built as (`export_filename` in `run_pipeline.py`)

```
<capture>_<run_id>_splat_<platform_label>_<env_label>_<x>steps_from<y>run_<eval token>[_dsN]_<colmap data_type>.ply
```

`<capture>` is `capture_rel`'s last component, so it names the capture under
both layouts. `dsN` appears whenever the effective downscale factor is known,
which is what stops two resolutions of one capture overwriting each other.

`<x>steps_from<y>run` is always written in full: `x` is the number of training
steps the exported checkpoint holds and `y` is the run's `max_num_iterations`. A
run's final checkpoint reads `30000steps_from30000run` (the final checkpoint file
is named one step lower, `step-000029999`, but holds all 30,000 steps); an earlier
checkpoint exported with `checkpoint_interval` reads `15000steps_from30000run`, so
it cannot be mistaken for a run that was configured to stop at 10000.

`<eval token>` says which photographs the run trained on, and is always present:
`evalall` (every photograph), `evalfrac90` (`fraction`, 90% train; a fraction is
written as a percentage, with `p` for a decimal point, so 0.925 is `evalfrac92p5`)
or `evalint8` (`interval`, every 8th held out). It is read from the exported run's
own `config.yml`, which records what training actually did, and not from the INI,
which may have been edited since. If the two disagree the run says so and names the
file by the run. Before 2026-10-05 the name carried only `<iterations>steps`.

### `[host]`

Optional. How the stages may use the machine they run on. The whole section can
be absent, and with both keys empty every command is exactly what it was before
the section existed. Mostly for WSL2: see `QUICKSTART.md`, "Memory: WSL can
empty Windows' RAM", for the mechanism and measurements.

| Key | Required | Default | Controls |
|---|---|---|---|
| `memory_high` | no | empty | A cgroup v2 `MemoryHigh` for each external stage command (samask, `colmap`, `ns-process-data`, `ns-train`, `ns-export`), for example `8G` or `6000M`: a whole number with an optional `K`, `M`, `G` or `T` suffix (powers of 1024; lowercase is accepted and upper-cased). Below `512M` is refused as a likely typo. Each command is prefixed with `systemd-run --user --scope --quiet -p MemoryHigh=<value>`, so the file cache the command creates is charged to it and evicted at the cap instead of growing the WSL VM. MemoryHigh throttles and never kills. Before the first stage the runner checks that such a scope can be created (`systemd-run --user --scope --quiet -p MemoryHigh=64M true`) and that the user manager delegates the `memory` controller; if not, the run stops with the reason rather than running uncapped. `--dry-run` prints the prefixed commands without that check. The optional `gauss_to_pc` conversion is not wrapped. |
| `process_cpus` | no | empty | A CPU list as `taskset -c` reads it (`0,1`, `0-3`, `0-3,6`). `ns-process-data` (and its ffmpeg downscale) then runs only on those CPUs. Other stages are not affected. Whether the CPUs exist is checked at run start, not at load. |

Any other key in `[host]` is refused, because a misspelled `memory_high` would
otherwise leave a run uncapped while the config reads as capped. Set values are
recorded in the archived config's `[run-record]` (`memory_high`, `process_cpus`);
unset ones are not written there.

### `[mask]`

Optional. Makes the masks as part of the run, by driving a separate `samask`
checkout (`MASKING.md`, "Generating the masks: the mask stage"). The whole
section can be absent, and with `object` empty no mask is ever generated.

| Key | Required | Default | Controls |
|---|---|---|---|
| `object` | no | empty | What to segment, in English words such as `plant` or `toy figure`: samask's text prompt. Letters, digits, spaces, hyphens and apostrophes; read in lowercase. Acts only with `[dataset] use_masks = true` on a capture that supplies no masks. |
| `score_thresh` | no | `0.5` | Between 0 and 1. Every detection scoring above it joins the mask, so it decides which objects are kept, not how good the mask is. Tune it per capture. |
| `device` | no | `cpu` | `cpu` or `cuda`, passed to samask. |
| `samask_dir` | when generating | empty | The samask checkout, holding `01_segmask_sam3_hq.py`, its own `.venv` and its weights. An absolute path; `~` is allowed. |

Any other key in `[mask]` is refused. A run that names an object records in
`run-log.csv`'s `note` column what was generated, or why nothing was, and
`mask_source` (`generated` or `supplied`) in the archived config's `[run-record]`.

## Validation behaviour

`load_config()` raises `ConfigError` for a missing file, a missing section, a
missing or empty required key, a value of the wrong type, an out-of-range
enumerated value, or a required path that does not exist. Every message names
both the key and the config file. Nothing falls back silently.

The three paths checked for existence are `data_root`, the datasets directory
and the dataset image directory. Pass `validate_paths=False` to inspect a config
on a machine where the data is not mounted.
