# jsps-dt4ag pipeline (alpha)

This directory holds the reconstruction pipeline. Until it was committed this
repository held only the demo page in `docs/`, while the working code sat
unversioned on a removable drive.

**Treat this as an alpha, not a release.** What that means concretely, as of
2026-08-11:

- **It has been run end to end and had its output verified**, including twice on
  a clean `ubuntu:24.04` machine carrying no conda, no CUDA toolkit and no
  compiler.
- **Nothing is hardcoded any more.** Every path and parameter comes from one INI
  file, and the Python environment is reproducible from `pyproject.toml` and
  `uv.lock` at the repository root via `uv sync --frozen`.
- **Nobody but its author has installed it from scratch**, which is the open
  question the alpha exists to answer.
- **It accepts still photographs or extracted video frames, with optional
  separate mask files**, and composites supplied masks itself (`[dataset]
  use_masks`, since v0.2.0). One capture can carry several mask sets as
  `masks_<variant>/` siblings, selected by name with `[dataset] mask_variant`
  and never guessed between. When a capture has no masks and `[mask] object`
  names the subject, a `mask` stage makes them by running a separate `samask`
  checkout. It does not decode movies: extracting video frames is an external
  preparation step documented in `QUICKSTART.md`.
- **There is no `CITATION.cff` file yet; the repository has an MIT `LICENSE`.** See "Known gaps" below.

## What is here

| Path | What it is |
|---|---|
| `notebooks/nerfstudio-pipeline-06.ipynb` | The same four stages, interactively. Kernel `dt4ag-uv`, the SAME uv environment the CLI uses. Kept for exploration; `run_pipeline.py` is the supported path. |
| `run_pipeline.py` | The same pipeline as a command-line runner, no Jupyter. See "The runner's options" below. |
| `dt4ag_config.py` | The INI config loader both of the above read, so they cannot drift. |
| `colmap_threads.py` | Chooses COLMAP's `--num_threads` from the memory available just before the `colmap` stage (`[colmap] num_threads = auto`, the default). Its measured per-thread constants (COLMAP 3.12.0) are kept together at the top. See QUICKSTART, "COLMAP threads and memory". |
| `windows_host.py` | Reads Windows' available RAM and commit headroom from inside WSL2 through `powershell.exe`, and holds `wsl-guard.py`'s default thresholds. Shared by `wsl-guard.py` and `colmap_threads.py`. |
| `scripts/organ-analysis/` | Experimental separate CPU command for per-leaf point labels and a provisional skeleton from an existing model/cameras/masks. Includes a source/provenance bundle and offline viewer; see its README for the explicit JSON config. Also holds a memory-lean 3D clustering command that splits an export showing several separate objects into per-object derivative PLYs from an explicit selection, a packaging command that turns a reviewed result into a versioned, relocatable folder with a validator, single-part export and an offline selection viewer, and an orientation command that estimates the scene up (soil plane first, camera mean image-up as fallback), per-object vertical axes and the vertical-stacking assignment of detached clusters. Opt-in skeleton analysis consumes recorded orientation, reports base/apex candidates, and refuses ambiguous automatic choices while preserving explicit apex overrides. A separate partial semantic package preserves source bytes and saved opaque identities, with queries that distinguish geometric candidates from accepted topology. Frame-calibration commands record an upright, metric object frame (orientation-stage up and origin, scale from ruler marks clicked in an offline HTML tool) and transform whole splat exports into it, optionally with a display-only SuperSplat copy. |
| `scripts/rgb-mask/` | Applies masks to RGB images as an alpha channel. **The pipeline calls this itself** when `[dataset] use_masks = true`, as a pre-step before any stage runs (`composite_masked_images`). Still runnable by hand for masking a set outside a pipeline run. This is the route that actually removes background geometry: see [`MASKING.md`](MASKING.md). |
| `scripts/video-frames/` | Prepares a movie as a capture, outside the pipeline: `review` hashes it and makes contact sheets so you can choose a range and interval; `extract` writes a hash-checked, provenance-recorded frame set into a new capture; `subset` makes sparser captures from it as symlinks, copying nothing. Never launches a stage. The workflow is in [`QUICKSTART.md`](QUICKSTART.md#video-derived-image-sequences). |
| `scripts/frame-selection/` | Chooses which frames of an existing capture to keep, outside the pipeline: `preview` writes an offline page where you exclude frame ranges per clip and thin to every Nth frame (optionally beside tags from a prior camera review) and download a selection JSON; `build` validates it against the unchanged source and writes a new capture of relative symlinks (or copies with `--materialize`) with the selection in its provenance. Never touches the source images; masks are not copied. See its README. |
| `scripts/run-builder/` | A local web page that asks for the inputs of a run (capture or collection, masks, mask prompts, settings) and writes the config and the exact commands to run: samask commands, dry run, real run. Keys, defaults and help come from `dt4ag_config.config_schema()`. An optional 127.0.0.1 server browses folders, validates with `load_config` and the dry run, and saves configs without overwriting. Runs nothing itself. |
| `VIDEO-WORKFLOW.md` | **Start here for a video.** Every step from the video file to the splat as copy-paste commands: review page, choose the interval, extract, config, solve cameras, camera review, train and export. |
| `CAMERA-PROFILES.md` | What the pipeline does about lens distortion and how to use a camera with it; empirical per-camera COLMAP models, fitted intrinsics and Nerfstudio transform representations, including the DJI Osmo Action 6 precedent and its limits. |
| `scripts/wsl-guard/` | Runs `run_pipeline.py` on WSL2 under a guard that watches Windows' available RAM (and optionally a drive's free space) from the Windows side: refuses to start without headroom, releases WSL's file cache when RAM runs low, and stops only its own run before Windows runs out (exit 75; refusal 76). Records the run's cgroup memory and OOM kills, and `--emulate-vm 8G:4G` tests whether a run fits a 16 GB Windows machine. Pairs with the `[host] memory_high` config key, which caps each stage. See QUICKSTART, "Memory: WSL can empty Windows' RAM". |
| `scripts/camera-review/` | Draws the camera path over the sparse points and reports registration counts plus an advisory warning for an extreme adjacent-camera jump after the `colmap` and `process` stages, so a suspicious solve is easier to catch before training. See its README. |
| `scripts/ply-check/` | Read-only integrity check of exported splat PLY files: vertex count, sha256, non-finite values (a failure, exit 1), opacity and scale statistics, and an optional centers preview (not a render). Text or `--json`. |
| `scripts/splat-axis-convert/` | Converts a Nerfstudio z-up Gaussian-splat PLY into a separate y-up file, optionally adding a SuperSplat display-only copy; see its README for the terminal procedure. |
| `scripts/camera-path/` | Builds a stabilized, programmatic Nerfstudio camera path from solved frame poses, with a small reveal move and provenance sidecar; see its README for the render command. |
| `RUN-FLOW.md` | The runner's control flow and every point at which it refuses to continue. For debugging a failed run or extending the runner. |
| `LAYOUT.md` | The directory structure the pipeline expects: what a capture is, the `images/` discovery rule, and the input-versus-derived split. |
| `COORDINATE-FRAMES.md` | Which coordinate frame the COLMAP model, `transforms.json` and the export are in, how a camera pose maps into the export's frame, and how frame names map to photographs. Read before projecting an export into the photographs. |
| `AGENT-OPERATION.md` | Driving the pipeline with an AI agent (OpenCode) on a local model (Ollama): install, model context, data-folder permissions, and a first dry-run request. |
| `MASKING.md` | Why a separate mask file and a premade alpha image produce very different reconstructions (76x difference in gaussian count), which mode to use when, and the fix. |
| `run_collection.py` | Runs every capture beneath a collection, one at a time, from one base config, and skips captures whose catalog record proves they completed. `--dry-run` lists the plan. See `SEQUENTIAL-RUNS.md`. |
| `SEQUENTIAL-RUNS.md` | Collection runs with `run_collection.py`: discovery, per-capture configs, when a capture counts as completed, the conservative choices still open, and the gaps that remain. |
| `scripts/sam/` | SAM helper scripts used while producing masks. |
| `scripts/mask-analysis/` | The UT-vs-KU mask agreement study: per-image IoU comparison and CSV analysis. |

## What is deliberately not here

- **Notebooks `01` to `05`.** The notebook file is one pipeline in six
  copy-and-modify generations, not six stages of a run. `06` is the only one
  that reflects current practice. The earlier five still exist on the source
  drive and are not included, both to keep this commit readable and because two
  of them exceed 5 MB.
- **The data.** Roughly 99 GB of datasets, COLMAP workspaces and nerfstudio
  outputs, plus archived runs. It is excluded by `.gitignore` and needs a
  separate home, most likely a dataset DOI.
- **`samask`.** The segmentation code the `mask` stage runs lives in a
  separate repository of its own, and is only ever a subprocess (`MASKING.md`). Note that `scripts/mask-analysis/compare_masks.py`
  is a duplicate of the copy in that repository; which one is canonical is
  not yet decided.
- **Video decoding and frame sampling.** Prepare and review a normal image
  capture before running this pipeline. Follow the video-derived sequence
  workflow in `QUICKSTART.md`.

## Installing and running it

**Not here. See [`QUICKSTART.md`](QUICKSTART.md).**

That file is the single place the install and run procedure is written down, so
that the two cannot drift. It covers the whole path from a bare machine: the
prerequisites, cloning, `uv sync --frozen`, the COLMAP recipe, the config keys,
and what to check afterwards.

This file describes what is *in* this directory and how the runner behaves. It
deliberately carries no install steps.

Everything the notebook used to have typed into cells now comes from an INI
file; see `configs/README.md`. Real run configs are gitignored because they
carry real dataset names and paths.

## The runner's options

`run_pipeline.py` runs the same four stages as the notebook, reading the same
INI file through the same loader, with no Jupyter and no kernel involved:

```bash
uv run python pipeline/run_pipeline.py --config pipeline/configs/my-run.ini
```

| Option | What it does |
|---|---|
| `--config PATH` | The config to use. Without it: `$DT4AG_CONFIG`, then `configs/example.ini` found by walking up from the working directory. |
| `--stage NAME` | Run only these stages, from `mask`, `colmap`, `process`, `train`, `export`. Repeatable and comma-separated (`--stage train,export`). They always execute in pipeline order whatever order you name them in. |
| `--from-stage NAME` | Resume: this stage and everything after it. Mutually exclusive with `--stage`. |
| `--run-id ID` | Address an existing run instead of deriving a new id. |
| `--dry-run` | Print the exact commands and paths, execute nothing. |
| `--allow-viewer-hang` | Permit `[train] quit_on_train_completion = false`. |

Start with `--dry-run`. It resolves the config, derives the run id, counts the
input images and prints every command verbatim, in about a second.

The runner exits non-zero on the first failure and never continues past one:
`2` for a configuration error, `1` for a stage failure, `130` on Ctrl-C. It
checks every subprocess return code, and then checks the artefact each stage
claims to have produced: a sparse model after COLMAP, `transforms.json` after
`ns-process-data`, and after export a `.ply` that exists, is bigger than a bare
header, and declares a non-zero vertex count in that header. A success message
from a tool is not accepted as evidence.

Three things worth knowing before a long run:

- **Prerequisites are checked first**, and only the ones the selected stages
  need. A missing `colmap`, a COLMAP that cannot load `libcudart.so.12`, a
  missing `ns-*` command or a torch that reports no CUDA device all fail
  immediately with a message naming the fix, rather than forty minutes in.
- **Set `[train] quit_on_train_completion = true` for command-line runs.**
  Otherwise `ns-train` keeps its viewer alive after training finishes and never
  exits, which deadlocks a non-interactive run. The runner refuses to start the
  train stage otherwise; `--allow-viewer-hang` overrides that.
- **Resuming needs the run id.** With `[run] date` and `run_count` left blank,
  the id auto-increments, so a second invocation derives a *new* id rather than
  the one you meant. Either resume within one invocation (`--from-stage`), or
  pass `--run-id`, or pin the values in the config. A stage that needs a COLMAP
  workspace which does not exist says exactly this instead of failing obscurely.

Checkpoint discovery before export requires **both** a `config.yml` and a real
checkpoint file: a crashed `ns-train` leaves a run directory holding `config.yml`
and no weights, and `ns-export` against it dies deep inside the checkpoint
loader. Run directories predating the training this invocation performed are
also refused, so a failed training run cannot be papered over by exporting an
earlier one.

**Commit the notebook with its cell outputs cleared.** Executed cells store
real dataset paths inside the `.ipynb`; `tests/test_notebook_outputs.py` fails
the build if any tracked `.ipynb` has stored outputs or an execution count. To clear them, run
`nbstripout NOTEBOOK` (`pip install nbstripout`, optional) or
`jupyter nbconvert --clear-output --inplace NOTEBOOK`.

## Settings for a test run

**When you are testing the pipeline rather than producing a result, use
`downscale_factor = 4` and `max_num_iterations = 10000`** (Alex, 2026-08-18).

```ini
[train]
max_num_iterations = 10000
downscale_factor = 4
```

Measured on a 120-image session at 5184x3456 on a 6 GB card: downscale 4 with
30000 iterations takes ~22 minutes end to end, downscale 2 with 30000 takes ~45.
Dropping to 10000 iterations cuts that again. A test is asking "did the pipeline
do the right thing", and that question is answered at 10000 iterations and
quarter resolution just as well as at 30000 and half, for a third of the wall
clock.

Two caveats worth knowing rather than rediscovering:

- **Pin `downscale_factor` explicitly for tests.** Left at `0`, nerfstudio picks
  by probing the pyramid on disk, so a test's resolution depends on what happens
  to be there and is not reproducible between datasets.
- **Do not compare a test run against a production run.** Resolution and step
  count both change gaussian counts, so a comparison is only meaningful between
  runs that share them. This is what the `dsN` segment in the export filename is
  for.

## Known gaps

- **The notebook carries scratch cells** (repeated `!ls` variations) and an
  empty `TODO` cell in the middle of the pipeline.
- **The masking script fails silently.** See `scripts/rgb-mask/README.md`.
- **No `CITATION.cff` file yet**, and no evaluation step: the pipeline ends
  at export. (`ns-eval` has to be run by hand.)
- **COLMAP and ffmpeg are still outside the lockfile.** They are binaries and
  cannot come from uv. See the COLMAP recipe in `QUICKSTART.md`.

## Portable provenance catalog

`plant_catalog.py` (`CatalogJob`) owns optional canonical catalog v1 emission.
Enable it on a user-run invocation with `--catalog-root-id wsl-data
--catalog-root "$HOME/data" --catalog-capture-id YOUR-STABLE-CAPTURE-ID`.
Use a kebab-case capture ID and reuse it only for the same capture. The equivalent
variables are `PLANT_CATALOG_ROOT_ID`, `PLANT_CATALOG_ROOT`, and
`PLANT_CATALOG_CAPTURE_ID`; flags take precedence. All referenced data paths must
resolve beneath the configured root. No catalog writes occur during `--dry-run`.

Records go under the configured root's `catalog/`. `run_pipeline.main` records
an invocation before prerequisites or expensive stages, freezes the input INI,
links a tool-output log, and finalizes ordinary success, failure, Ctrl-C and
SIGTERM.
`verify_export` is followed by artifact emission only after export checks pass.
An abrupt machine loss can leave a running job for later reconciliation.
No result is automatically accepted by this writer. Large outputs stay in place;
checksums stay null unless `--catalog-hash-artifacts` is given, and biological
facts that were not measured stay null. Fields are in `CATALOG-RECORDS.md`. Configure the
consumer's mapping for the same root ID to discover records. This feature does
not publish data or settle retention and backup policy.
