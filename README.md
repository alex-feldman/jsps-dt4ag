# jsps-dt4ag

Turn a set of photographs into a 3D Gaussian splat. Built for time-series
digital-twin work on plants, but **object-agnostic**: it reconstructs arbitrary
scenes and contains no subject-specific logic.

An optional experimental post-processing command now supplies plant-specific
leaf labeling and provisional skeleton extraction from an existing model and
masks: [`pipeline/scripts/organ-analysis/`](pipeline/scripts/organ-analysis/README.md).
It runs on CPU and does not change the reconstruction stages. It also provides
an additive partial semantic package with saved source-bound identities and
explicit unresolved insertion candidates. Accepted anatomical topology and
backend adoption remain separate from this prototype. Frame-calibration tools
map a reconstruction into an upright, metric plant frame from the orientation
stage and ruler marks clicked on photographs, and can transform a whole splat
export into that frame (with an optional display-only copy for SuperSplat).

### [See a reconstruction in your browser](https://alex-feldman.github.io/jsps-dt4ag/)

No install needed to look. The demo page renders finished splats interactively.

## What it does

Four stages, run from one command and one INI config file:

```
COLMAP structure-from-motion  ->  ns-process-data  ->  ns-train splatfacto  ->  ns-export
```

It exits non-zero on the first failure, and verifies the artefact each stage
claims to have produced rather than trusting a success message.

## Run it yourself

```bash
git clone https://github.com/alex-feldman/jsps-dt4ag.git
cd jsps-dt4ag
scripts/install.sh
```

Then follow [`pipeline/QUICKSTART.md`](pipeline/QUICKSTART.md) for
installation and general pipeline use. For a movie capture, follow
[`pipeline/VIDEO-WORKFLOW.md`](pipeline/VIDEO-WORKFLOW.md). An AI agent
working from this checkout should read [`AGENTS.md`](AGENTS.md) first. To
drive the pipeline with an agent on a model running on your own machine, with
no hosted-model subscription, see
[`pipeline/AGENT-OPERATION.md`](pipeline/AGENT-OPERATION.md).

To fill in a run in a form instead of editing an INI file, use the **run
builder**: `uv run python pipeline/scripts/run-builder/serve.py`, then open
`http://127.0.0.1:8765/`. It writes the config and prints the commands to run;
it runs nothing itself. Setup and a first run:
[`pipeline/scripts/run-builder/README.md`](pipeline/scripts/run-builder/README.md).

`scripts/install.sh` handles the system packages, `uv`, the COLMAP 3.12.0 CUDA
prefix and the locked Python environment, then verifies the result. It was run
on a bare `ubuntu:24.04` holding no compiler, `curl`, `git` or Python and
completed unaided; the pipeline then reproduced this project's reference
reconstruction to within 0.008 dB. Re-running it takes about three seconds and
skips whatever is already installed.

A **[sample dataset](https://drive.google.com/file/d/1Co9RLorlKGWBHSfN6WihAmzLryW_W2Ji/view?usp=sharing)**
(2.2 GB, 120 masked images) is published. It is the exact data behind the
reference numbers, so it is what a fresh install should be checked against:
expect roughly 1,300 to 1,360 gaussians at **PSNR ~46.5**, in about 20 minutes.

## Check these before investing time

Each one stops the pipeline rather than slowing it, and none is fixable by
configuration.

| | |
|---|---|
| **Linux x86-64 only** | Deliberate scope for this release. Native Windows and macOS are later work. **WSL2 works, tested 2026-08-28**: `install.sh` ran unaided and the pipeline reproduced the reference reconstruction. Two host-side settings are needed first and neither is visible from inside Linux, see "WSL2, on Windows" in `pipeline/QUICKSTART.md`. On a machine with limited RAM, WSL's file cache can also empty Windows' RAM mid-run; set `[host] memory_high` and see "Memory: WSL can empty Windows' RAM" in the same file. |
| **NVIDIA GPU, Volta through Hopper** | **RTX 50 series (Blackwell) and Pascal do not work.** The prebuilt gsplat wheel contains no code for them and no PTX to JIT from. The runner checks at startup and refuses to begin. |
| **A GPU is required, not preferred** | Training and export have no CPU path: the rasteriser is CUDA-only. The first two stages do run on CPU. |
| **Disk and time** | About 7.4 GB for the environment and 6 GB for the COLMAP prefix. The first install is dominated by downloads and has taken anywhere from minutes to several hours depending on the PyPI CDN. |

Blackwell support is a hard gate on the 1.0 release, not an accepted permanent
limit.

## What this repository does not do

**The pipeline consumes images and does not decode video.** Segmentation lives in
the separate `samask` repository; with `[mask] object` set, a `mask` stage runs a
local checkout of it to make the masks a capture lacks. When mask files are
supplied, `[dataset] use_masks = true` makes the pipeline composite them as
alpha before the stages. A movie can be used by first extracting a curated,
reviewed set of ordered
frames into a normal capture `images/` directory, then running the image
pipeline. Keep the extraction interval and timestamp provenance with the
capture; the whole path from a video to a splat, as plain commands, is
[`pipeline/VIDEO-WORKFLOW.md`](pipeline/VIDEO-WORKFLOW.md), and
[`pipeline/scripts/video-frames/`](pipeline/scripts/video-frames/README.md)
does the review and extraction with provenance;
[`pipeline/scripts/frame-selection/`](pipeline/scripts/frame-selection/README.md)
makes a new capture from a reviewed selection of an existing capture's frames.
See the
[video-derived image sequence workflow](pipeline/QUICKSTART.md#video-derived-image-sequences)
for the verified steps and timestamp limits. Raw images can also be
reconstructed with `use_masks = false`, including their background.

The datasets are not here either: roughly 99 GB of images, COLMAP workspaces
and training outputs live outside version control.

## Status: alpha

The pipeline has been run end to end and had its output verified, including on
clean machines that started with nothing. It is installable and reproducible.

What that does **not** yet mean: nobody outside this project has installed it,
it has no `CITATION.cff` file yet, and the evaluation methodology
described on parts of the wiki has not been run. Treat published numbers as
coming from this project's own runs.

## Where things are

| | |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Repo-local instructions for AI agents working from this checkout. |
| [`pipeline/AGENT-OPERATION.md`](pipeline/AGENT-OPERATION.md) | Running an agent (OpenCode) on a local model (Ollama): setup, data-folder permissions, a first dry-run request. |
| [`pipeline/COORDINATE-FRAMES.md`](pipeline/COORDINATE-FRAMES.md) | Which coordinate frame each output is in, and how to project an export back into the photographs. |
| [`pipeline/QUICKSTART.md`](pipeline/QUICKSTART.md) | **Start here to run it.** Install and use, from nothing. |
| [`pipeline/README.md`](pipeline/README.md) | What is in the pipeline directory, and the runner's options. |
| [`pipeline/configs/README.md`](pipeline/configs/README.md) | Every configuration key. |
| [`pipeline/scripts/run-builder/README.md`](pipeline/scripts/run-builder/README.md) | The run builder: a local page that writes a config and the commands to run it. |
| [`scripts/install.sh`](scripts/install.sh) | The automated install. `--dry-run` prints every command it would run. |
| [Project wiki](https://github.com/alex-feldman/jsps-dt4ag/wiki) | Background and context. It carries no install steps by design. |
| [Demo page](https://alex-feldman.github.io/jsps-dt4ag/) | Published from `docs/` on this branch. |
