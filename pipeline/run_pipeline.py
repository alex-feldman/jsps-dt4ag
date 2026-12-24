#!/usr/bin/env python3
"""Command-line runner for the jsps-dt4ag reconstruction pipeline.

Same five stages as ``notebooks/nerfstudio-pipeline-06.ipynb``, no Jupyter:

    1. colmap  : ``colmap automatic_reconstructor``
    2. process : ``ns-process-data images --skip-colmap``
    3. train   : ``ns-train <method>``
    4.           latest-checkpoint discovery
    5. export  : ``ns-export <format>``

Before them, a ``mask`` stage runs samask when ``[mask] object`` names something
to segment and the capture supplies no masks.

Usage, with the reconstruction environment already activated::

    conda activate ns-l-oci
    python pipeline/run_pipeline.py --config pipeline/configs/my-run.ini

Configuration comes from the same INI loader the notebook uses
(``dt4ag_config.py``), so the two cannot drift. Nothing is configured on the
command line except which stages to run and whether to execute anything at all.

Design rule, inherited from the config loader: **fail loudly**. Every
subprocess return code is checked, every artefact a stage claims to have
produced is looked for on disk, and the run stops at the first failure with a
non-zero exit status. This codebase has a documented history of succeeding
loudly while producing nothing; nothing here is allowed to repeat it.
"""

from __future__ import annotations

import argparse
import configparser
import datetime as _dt
from dataclasses import asdict
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from plant_catalog import CatalogJob
import colmap_threads  # noqa: E402

from dt4ag_config import (  # noqa: E402
    ConfigError,
    Dt4agConfig,
    eval_token,
    detect_nerfstudio_version,
    find_config,
    held_out_count,
    load_config,
    read_capture_metadata,
)

__all__ = [
    "STAGES",
    "StageError",
    "build_parser",
    "parse_args",
    "resolve_stages",
    "discover_checkpoint",
    "list_checkpoints",
    "select_checkpoints",
    "checkpoint_steps_label",
    "config_for_step",
    "read_run_eval_token",
    "colmap_command",
    "decide_colmap_threads",
    "process_command",
    "train_command",
    "export_command",
    "export_filename",
    "host_command",
    "check_host_limits",
    "resolve_downscale_factor",
    "count_images",
    "selected_images",
    "ini_sections",
    "read_ply_vertex_count",
    "verify_downscale_pyramid",
    "sfm_input_path",
    "stage_sfm_inputs",
    "composite_masked_images",
    "samask_command",
    "check_samask",
    "generate_masks",
    "main",
]

#: The pipeline's stages, in the only order they can legally run.
#: ``mask`` is dropped from a run that has no masks to generate (``active_stages``).
STAGES: Tuple[str, ...] = ("mask", "colmap", "process", "train", "export")

#: samask's entry script and interpreter, relative to ``[mask] samask_dir``.
#: samask runs on its own Python and torch (``MASKING.md``), so it is only ever
#: a subprocess. The interpreter is called directly: ``uv run`` would first sync
#: samask's environment, which can uninstall packages its lockfile omits.
SAMASK_SCRIPT = "01_segmask_sam3_hq.py"
SAMASK_PYTHON = Path(".venv") / "bin" / "python"

#: The last bytes of every complete PNG: its IEND chunk.
PNG_TRAILER = b"IEND\xaeB`\x82"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

#: nerfstudio's ``MAX_AUTO_RESOLUTION``, the longest edge its dataparser will
#: train at when it picks the downscale factor itself. Mirrored rather than
#: imported because this runner must be able to report the problem in an
#: environment where nerfstudio is not importable, and because a value that
#: drifts is caught by ``test_run_pipeline.py``, which asserts the two agree
#: whenever nerfstudio IS importable.
MAX_AUTO_RESOLUTION = 1600

#: A gaussian-splat PLY smaller than this is a header with no geometry behind
#: it. The real thing runs to tens of megabytes.
MIN_EXPORT_BYTES = 1024

CATALOG_COMMAND_LOG = None

#: Timestamped nerfstudio run directories are named like ``2026-08-07_170701``.
RUN_DIR_TIMESTAMP_FORMAT = "%Y-%m-%d_%H%M%S"


class StageError(Exception):
    """A stage failed, or produced nothing that can be handed to the next one."""


#: Exit code for SIGTERM, as a shell reports it (128 + 15).
EXIT_TERMINATED = 128 + signal.SIGTERM


class Terminated(BaseException):
    """SIGTERM while a catalog job is active, raised so the job is finalized.

    A BaseException, like KeyboardInterrupt, so no ``except Exception`` on the
    way up can swallow it.
    """


def _raise_terminated(signum, frame):
    raise Terminated()


def _catch_sigterm():
    """Install the SIGTERM handler; return what to restore, or None if not possible."""
    try:
        previous = signal.signal(signal.SIGTERM, _raise_terminated)
    except ValueError:  # not the main thread
        return None
    return signal.SIG_DFL if previous is None else previous


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------

def _now() -> str:
    return _dt.datetime.now().strftime("%H:%M:%S")


def log(message: str) -> None:
    print(f"[{_now()}] {message}", flush=True)


def log_banner(message: str) -> None:
    print(f"\n[{_now()}] {'=' * 8} {message}", flush=True)


def format_elapsed(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def render(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


# --------------------------------------------------------------------------
# command construction, mirroring the notebook cell for cell
# --------------------------------------------------------------------------

def sfm_input_path(cfg: Dt4agConfig, workspace: Path) -> Path:
    """The directory COLMAP and ns-process-data are pointed at.

    Three cases, in order:

    - ``use_masks``: the composited masked-image directory. Masking is applied
      BEFORE any stage runs, so from here the pipeline is the same one that
      always required masked images to be supplied by hand. Nothing downstream
      knows masking happened.
    - the config filters files out of the dataset directory: a staged tree
      holding only the photographs, built beside the workspace so it is obvious
      which run it belongs to and is thrown away with it.
    - otherwise: the dataset directory itself.

    COLMAP and ns-process-data MUST receive the same directory. With
    ``--skip-colmap``, nerfstudio converts the COLMAP model by looking each of
    its image names up in the rename map built from the files it copied
    (``colmap_utils.colmap_to_json``, a bare dict index), so a name COLMAP saw
    and ns-process-data did not is a KeyError.
    """
    if cfg.use_masks:
        return cfg.masked_images_path
    if not cfg.filters_dataset_files:
        return cfg.images_path
    return workspace.parent / f"{workspace.name}_sfm-input"


def _output_names(cfg: Dt4agConfig, photographs: Sequence[Path]) -> List[Path]:
    """The mask and composite path of each photograph, relative to its tree.

    Refuses two photographs that share one, such as ``a.jpg`` beside ``a.jpeg``.
    """
    names: dict = {}
    for photograph in photographs:
        relative = photograph.relative_to(cfg.images_path)
        name = relative.with_suffix(".png")
        if name in names:
            first, second = sorted((names[name].as_posix(), relative.as_posix()))
            raise StageError(
                f"{first} and {second} under {cfg.images_path} would share one "
                f"mask and one composite, {name.as_posix()}, so one would "
                f"silently replace the other.\n"
                f"  Rename one, or take it out of the capture."
            )
        names[name] = relative
    return list(names)


def _links_under(*trees: Path) -> List[Path]:
    """Every symlink already in these directories, without following any."""
    return [path
            for tree in trees
            for directory, subdirectories, files in os.walk(tree)
            for name in subdirectories + files
            if (path := Path(directory) / name).is_symlink()]


def _refuse_outputs_in_inputs(cfg: Dt4agConfig, outputs: Sequence[Path]) -> None:
    """Refuse, before anything is written or removed, an output that leads into the input.

    The config check covers the output roots; a symlink further down, such as a
    linked camera folder, shows only per file. Callers also pass the links
    already in their output directories, since samask picks some filenames
    itself (its run record, its previews).
    """
    for output in outputs:
        if cfg.is_input(output):
            raise StageError(
                f"{output} leads to {output.resolve()}, inside the input the "
                f"pipeline never writes to.\n"
                f"  Remove the symlink on the way there, or point the outputs "
                f"elsewhere in {cfg.source}."
            )


def composite_masked_images(cfg: Dt4agConfig) -> List[str]:
    """Composite each mask into its photograph's alpha channel, once, up front.

    This is the whole of mask support. It is a PRE-STEP, not a pipeline stage:
    it turns "raw photographs plus separate masks" into the masked-image
    dataset the pipeline has always consumed, and every stage after it is
    unchanged and unaware.

    Why alpha and not nerfstudio's ``mask_path``: a mask file drops pixels from
    the LOSS, so background gaussians get no gradient and survive as floaters.
    An alpha channel makes splatfacto composite the ground truth against the
    same background colour it renders behind the gaussians, so an EMPTY
    background scores perfectly and, with ``background_color = random``, any
    opaque gaussian there is penalised every iteration and culled. Measured on
    one subject: 1,276 gaussians via alpha against 96,688 via mask file. Full
    evidence in ``MASKING.md``.

    Delegates to ``scripts/rgb-mask/rgb-mask-batch.py``, which already pairs by
    relative path, applies the mask as alpha and writes PNG. It predates this
    function by months and was previously run by hand.

    Idempotent: an output directory already holding a composite for every
    photograph is left alone, because recompositing is minutes of work and
    gigabytes of writes for a byte-identical result.
    """
    photographs = [p for p in count_images(cfg.images_path) if cfg.is_photograph(p)]
    if not photographs:
        raise StageError(f"no photographs under {cfg.images_path} to composite.")

    names = _output_names(cfg, photographs)
    _refuse_outputs_in_inputs(cfg, [
        cfg.masked_images_path, *(cfg.masked_images_path / n for n in names),
        *_links_under(cfg.masked_images_path),
    ])

    missing = [p for p in photographs if cfg.mask_for(p) is None]
    if missing:
        shown = ", ".join(p.name for p in missing[:3])
        if cfg.generates_masks:
            raise StageError(
                f"{len(missing)} of {len(photographs)} photographs have no "
                f"generated mask under {cfg.masks_path}: {shown}.\n"
                f"  Run the mask stage first: --from-stage mask, or --stage mask."
            )
        raise StageError(
            f"{len(missing)} of {len(photographs)} photographs have no mask "
            f"({', '.join(sorted(cfg.mask_extensions))} at the same relative "
            f"path under {cfg.masks_path}): {shown}.\n"
            f"  A partially masked dataset trains against inconsistent "
            f"supervision. Supply the missing masks, or set [dataset] "
            f"use_masks = false to reconstruct the full scene."
        )

    expected = set(names)
    present = set()
    if cfg.masked_images_path.is_dir():
        # A killed compositor leaves its temporary file behind, and SfM takes
        # every file in this directory. A camera folder may end .png.part too.
        for leftover in cfg.masked_images_path.rglob(".*.png.part"):
            if leftover.is_file():
                leftover.unlink()
        present = {
            q.relative_to(cfg.masked_images_path)
            for q in cfg.masked_images_path.rglob("*.png")
            if q.is_file()
        }
    # Reuse requires the set to match EXACTLY, not merely to contain what is
    # needed. A subset test answers "is everything I need here?" and never "is
    # anything here that should not be?", so a directory holding the right 120
    # composites plus 30 stale ones from an earlier version of the capture was
    # reused and handed whole to SfM, which reconstructed all 150. Nothing about
    # that is visible in the run.
    unexpected = present - expected
    if unexpected:
        shown = ", ".join(str(s) for s in sorted(unexpected)[:3])
        raise StageError(
            f"{cfg.masked_images_path} holds {len(unexpected)} composited "
            f"file(s) that do not correspond to any photograph under "
            f"{cfg.images_path}: {shown}.\n"
            f"  These would be fed to COLMAP and ns-process-data as if they "
            f"were part of the capture. This directory is derived and "
            f"rebuildable, so the fix is to delete it and let the run "
            f"recomposite:\n"
            f"    rm -rf {cfg.masked_images_path}"
        )
    if expected == present:
        return [
            f"masked images     : {len(expected)} already composited at "
            f"{cfg.masked_images_path}, reused"
        ]

    script = PIPELINE_DIR / "scripts" / "rgb-mask" / "rgb-mask-batch.py"
    if not script.is_file():
        raise StageError(f"{script} does not exist; cannot composite masks.")
    # The compositor pairs on ONE extension, so a config listing several has to
    # resolve to one here. Without this the script fell back to its own .png
    # default and a .bmp-mask capture passed every check in this function and
    # then failed on every file with a "missing mask" message naming the wrong
    # extension.
    mask_suffixes = sorted(cfg.paired_mask_extensions)
    if len(mask_suffixes) != 1:
        raise StageError(
            f"compositing needs exactly one mask extension, but [dataset] "
            f"mask_extensions in {cfg.source} lists "
            f"{', '.join(mask_suffixes) or '(none)'}.\n"
            f"  The compositor pairs a photograph with one mask by suffix. "
            f"Name the one your masks actually use."
        )
    cfg.masked_images_path.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            sys.executable, str(script),
            "--images", str(cfg.images_path),
            "--masks", str(cfg.masks_path),
            "--output", str(cfg.masked_images_path),
            "--mask-ext", mask_suffixes[0],
        ],
        "rgb-mask-batch",
        dry_run=False,
    )

    produced = {
        q.relative_to(cfg.masked_images_path)
        for q in cfg.masked_images_path.rglob("*.png")
        if q.is_file()
    }
    short = expected - produced
    if short:
        raise StageError(
            f"compositing produced {len(produced)} of {len(expected)} expected "
            f"masked images; {len(short)} missing, e.g. "
            f"{', '.join(str(s) for s in sorted(short)[:3])}."
        )
    surplus = produced - expected
    if surplus:
        raise StageError(
            f"compositing left {len(surplus)} file(s) under "
            f"{cfg.masked_images_path} with no matching photograph, e.g. "
            f"{', '.join(str(s) for s in sorted(surplus)[:3])}.\n"
            f"  SfM would consume them. Delete the directory and re-run; it is "
            f"derived and rebuildable."
        )
    return [
        f"masked images     : {len(expected)} composited to "
        f"{cfg.masked_images_path}"
    ]


def _photographs(cfg: Dt4agConfig) -> List[Path]:
    return [p for p in count_images(cfg.images_path) if cfg.is_photograph(p)]


def samask_command(cfg: Dt4agConfig, photographs: Sequence[Path]) -> List[str]:
    """samask for this capture. Everything it writes goes under ``derived/``.

    ``--log-dir`` and ``--preview-dir`` are named because samask's defaults put
    logs beside the photographs, in ``datasets/``, and previews among the masks.
    """
    root = cfg.generated_masks_root
    return [
        str(cfg.samask_dir / SAMASK_PYTHON), SAMASK_SCRIPT,
        "--images", str(cfg.images_path),
        "--masks", str(cfg.masks_path),
        "--prompt", cfg.mask_object,
        "--score-thresh", str(cfg.mask_score_thresh),
        "--device", cfg.mask_device,
        "--image-extensions", ",".join(sorted({p.suffix.lower() for p in photographs})),
        "--preview-dir", str(root / "preview"),
        "--log-dir", str(root / "logs"),
    ]


def samask_environment() -> dict:
    """This process's environment without what would point samask's Python at ours."""
    return {k: v for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}


def _is_complete_png(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            handle.seek(-len(PNG_TRAILER), os.SEEK_END)
            return handle.read() == PNG_TRAILER
    except OSError:  # absent, or shorter than the trailer
        return False


def photographs_without_mask(cfg: Dt4agConfig, photographs: Sequence[Path]) -> List[Path]:
    """The photographs whose generated mask is absent or was cut off mid-write."""
    return [p for p in photographs
            if (mask := cfg.mask_for(p)) is None or not _is_complete_png(mask)]


def check_samask(cfg: Dt4agConfig) -> None:
    """Refuse before the run starts when masks are still to be made and samask is not there."""
    if not photographs_without_mask(cfg, _photographs(cfg)):
        return
    for relative in (Path(SAMASK_SCRIPT), SAMASK_PYTHON):
        if not (cfg.samask_dir / relative).is_file():
            raise StageError(
                f"[mask] object = {cfg.mask_object} needs samask, but "
                f"{cfg.samask_dir / relative} does not exist.\n"
                f"  [mask] samask_dir in {cfg.source} must name a samask checkout "
                f"with its own .venv and weights (pipeline/MASKING.md)."
            )


def generate_masks(cfg: Dt4agConfig, dry_run: bool) -> List[str]:
    """The ``mask`` stage: one mask per photograph, made by samask.

    A complete set is reused without starting samask. An incomplete one is
    finished: samask skips the masks that exist, so a mask cut off by a killed
    run is deleted first or it would be skipped too. The directory is named by
    the settings (``dt4ag_config._generated_set_name``), so sets never mix.
    """
    photographs = _photographs(cfg)
    names = _output_names(cfg, photographs)
    root = cfg.generated_masks_root
    _refuse_outputs_in_inputs(cfg, [
        cfg.masks_path, root / "preview", root / "logs", cfg.masked_images_path,
        *(tree / n for tree in (cfg.masks_path, cfg.masked_images_path) for n in names),
        *_links_under(cfg.masks_path, root / "preview", root / "logs", cfg.masked_images_path),
    ])
    missing = photographs_without_mask(cfg, photographs)
    if not missing:
        return [f"generated masks   : {len(photographs)} already at {cfg.masks_path}, reused"]
    if not dry_run:
        for photograph in missing:
            partial = cfg.mask_for(photograph)
            if partial is not None:
                partial.unlink()
                log(f"incomplete mask   : removed {partial}")
            # Composites are reused by filename, so one made from an earlier mask
            # of this photograph would outlive the new mask.
            relative = photograph.relative_to(cfg.images_path).with_suffix(".png")
            (cfg.masked_images_path / relative).unlink(missing_ok=True)
    failure = None
    try:
        run_command(host_command(cfg, samask_command(cfg, photographs), "mask"), "samask",
                    dry_run, cwd=cfg.samask_dir, env=samask_environment())
    except StageError as exc:
        failure = exc
    if dry_run:
        return []
    missing = photographs_without_mask(cfg, photographs)
    if missing:
        shown = ", ".join(p.relative_to(cfg.images_path).as_posix() for p in missing[:5])
        raise StageError(
            (f"{failure}\n" if failure else "")
            + f"samask left {len(missing)} of {len(photographs)} photographs without "
            f"a mask: {shown}{', ...' if len(missing) > 5 else ''}.\n"
            f"  If its output above says no object was found, lower [mask] "
            f"score_thresh, reword [mask] object, or take those photographs out of "
            f"the capture. Otherwise fix the error it reports and run again: masks "
            f"already made are kept."
        ) from failure
    if failure:
        raise failure
    return [f"generated masks   : {len(photographs)} at {cfg.masks_path}",
            f"check them        : previews in {cfg.generated_masks_root / 'preview'}"]


def colmap_command(cfg: Dt4agConfig, workspace: Path,
                   threads: Optional["colmap_threads.ThreadsDecision"] = None) -> List[str]:
    """``colmap automatic_reconstructor`` for this config.

    ``threads`` is the run's thread decision (``decide_colmap_threads``); its
    ``--num_threads`` goes before ``extra_args``, and is left out when
    ``extra_args`` sets one itself or the config says ``all``.
    """
    command = [
        "colmap",
        "automatic_reconstructor",
        "--workspace_path", str(workspace),
        "--image_path", str(sfm_input_path(cfg, workspace)),
        "--data_type", cfg.resolve_colmap_data_type(),
        "--single_camera", str(cfg.colmap_single_camera),
        "--single_camera_per_folder", str(cfg.colmap_single_camera_per_folder),
        "--dense", str(cfg.colmap_dense),
    ]
    if threads is not None:
        command.extend(threads.command_args())
    command.extend(shlex.split(cfg.colmap_extra_args))
    return command


def decide_colmap_threads(cfg: Dt4agConfig, photographs: Sequence[Path]) -> "colmap_threads.ThreadsDecision":
    """COLMAP's thread count for this run, from ``[colmap] num_threads`` and ``extra_args``.

    With ``auto`` this reads the machine's memory now (Linux, the cgroup, and
    Windows on WSL) and the photographs' headers; see ``colmap_threads.py``.
    """
    return colmap_threads.decide_threads(
        cfg.colmap_num_threads, cfg.colmap_extra_args, photographs,
        memory_high=cfg.memory_high, source_file=cfg.source)


def process_command(cfg: Dt4agConfig, workspace: Path) -> List[str]:
    if cfg.scene_type == "video":
        # Not exercised by this pipeline; kept so the config value is honoured
        # rather than silently ignored.
        return [
            "ns-process-data", "video",
            "--data", str(cfg.video_path),
            "--output-dir", str(workspace),
        ]
    command = [
        "ns-process-data", "images",
        "--data", str(sfm_input_path(cfg, workspace)),
        "--output-dir", str(workspace),
    ]
    if cfg.skip_colmap:
        command.append("--skip-colmap")
    command += ["--colmap-model-path", cfg.colmap_model_path]
    return command


def train_command(cfg: Dt4agConfig, workspace: Path) -> List[str]:
    command = [
        "ns-train", cfg.train_method,
        "--data", str(workspace),
    ]
    # `use_scale_regularization` is a GAUSSIAN-SPLATTING model field: it
    # penalises anisotropic gaussians and no NeRF model has it. tyro rejects an
    # unrecognised option outright, so passing it unconditionally made
    # `[train] method` a lie: every non-splatfacto method died at startup even
    # though configs/README.md documents the key as "the nerfstudio method
    # name". Found 2026-09-05 while trying `method = nerfacto` to compare how
    # the two families degrade on a sparse-view capture.
    #
    # Checked against nerfstudio 1.1.5 rather than assumed: `ns-train splatfacto
    # --help` lists the flag, `ns-train nerfacto --help` does not.
    # `background_color` is NOT in the same class; both families accept it.
    if cfg.train_method.startswith("splatfacto"):
        command += [
            "--pipeline.model.use_scale_regularization",
            str(cfg.use_scale_regularization),
        ]
    command += [
        "--pipeline.model.background_color", cfg.background_color,
        "--output-dir", str(cfg.output_parent),
        "--viewer.quit-on-train-completion", str(cfg.quit_on_train_completion),
        "--max-num-iterations", str(cfg.max_num_iterations),
        "--logging.local-writer.max-log-size", str(cfg.max_log_size),
        # Both are TrainerConfig fields, so every nerfstudio method accepts
        # them. Without them nerfstudio saves every 2000 steps and DELETES all
        # but the newest, which leaves nothing to export an earlier step from.
        "--steps-per-save", str(cfg.steps_per_save),
        "--save-only-latest-checkpoint", str(cfg.save_only_latest_checkpoint),
    ]
    # `--vis` is passed only when it is not nerfstudio's default (`viewer`), so
    # every config written before the key existed produces the command it always
    # did. `viewer+tensorboard` makes nerfstudio evaluate during training and
    # write TensorBoard event files into the run directory;
    # --viewer.quit-on-train-completion above still ends the process.
    if cfg.vis != "viewer":
        command += ["--vis", cfg.vis]
    # The dataparser is a tyro SUBCOMMAND, not a nested config path: its flags
    # only exist as `... nerfstudio-data --eval-mode M ...`, appended after
    # every option of the parent command. `--pipeline.datamanager.dataparser.
    # eval-mode` looks right, matches how config.yml nests it, and is rejected
    # as an unrecognized option.
    #
    # The eval mode is ALWAYS passed, even at its default, so which photographs
    # a run trained on is stated rather than inherited from nerfstudio's
    # default (and so the exact command is the record). `fraction` takes
    # --train-split-fraction, `interval` takes --eval-interval, `all` takes
    # neither.
    #
    # --downscale-factor is left off entirely when 0, so nerfstudio keeps
    # choosing for itself and configs written before that key behave exactly as
    # they did.
    #
    # `nerfstudio-data` is also the default subcommand, and it is what a
    # workspace with a transforms.json resolves to anyway, so naming it changes
    # nothing else about the run.
    command += ["nerfstudio-data", "--eval-mode", cfg.eval_mode]
    if cfg.eval_mode == "fraction":
        command += ["--train-split-fraction", f"{cfg.train_split_fraction:g}"]
    elif cfg.eval_mode == "interval":
        command += ["--eval-interval", str(cfg.eval_interval)]
    if cfg.downscale_factor:
        command += ["--downscale-factor", str(cfg.downscale_factor)]
    return command


def resolve_downscale_factor(cfg: Dt4agConfig, workspace: Path) -> int:
    """The factor training will ACTUALLY use, not the one the config requested.

    ``[train] downscale_factor = 0`` delegates the choice to nerfstudio, which
    picks it by probing the pyramid on disk (``nerfstudio_dataparser._get_fname``):
    step down while the long edge is over ``MAX_AUTO_RESOLUTION`` AND the next
    level actually holds the first frame. The chosen value is then written to no
    artefact, because ``config.yml`` records the request (``null``), not the
    decision.

    That matters beyond tidiness: resolution changes a reconstruction more than
    most settings, and without this the resolution a run trained at is a
    property of what happened to be on disk that day. Mirrored here, rather
    than read back from nerfstudio, so the value is known BEFORE training and
    can be stamped into the artefacts training produces.

    Returns 0 only when it genuinely cannot be determined (no transforms.json),
    which callers should report rather than treat as a factor.
    """
    if cfg.downscale_factor:
        return cfg.downscale_factor
    transforms = workspace / "transforms.json"
    if not transforms.is_file():
        return 0
    try:
        meta = json.loads(transforms.read_text())
    except (OSError, ValueError):
        return 0
    frames = meta.get("frames") or []
    if not frames:
        return 0
    max_edge = 0
    for frame in frames:
        for key in ("w", "h"):
            value = frame.get(key, meta.get(key))
            if value:
                max_edge = max(max_edge, int(value))
    if not max_edge:
        return 0
    # The probe tests ONE filename, the first frame as listed (not sorted),
    # exactly as the dataparser does.
    first = Path(frames[0]["file_path"]).name
    exponent = 0
    while True:
        if max_edge / (2 ** exponent) <= MAX_AUTO_RESOLUTION:
            break
        if not (workspace / f"images_{2 ** (exponent + 1)}" / first).is_file():
            break
        exponent += 1
    return 2 ** exponent


def export_filename(
    cfg: Dt4agConfig,
    run_id: str,
    downscale_factor: int = 0,
    checkpoint_steps: Optional[int] = None,
    trained_eval_token: Optional[str] = None,
) -> str:
    """The notebook's export filename: the run's whole provenance in one name.

    ``downscale_factor`` joined the name on 2026-08-17. Without it, the same
    dataset reconstructed at two resolutions produces the same filename twice
    and the second export silently overwrites the first, which is exactly the
    comparison anyone changing the resolution is trying to make.

    The leading component is the CAPTURE, via ``capture_rel``. It used to be
    ``images_path.parent.name``, which names the capture only by coincidence of
    layout: under the canonical one it is right, and under a legacy one it
    names the collection, so every capture in a collection shared a prefix.

    The steps component is ALWAYS ``{x}steps_from{y}run``: ``x`` the training
    steps the exported checkpoint holds (``checkpoint_steps``, the run's own
    ``max_num_iterations`` for its final checkpoint), ``y`` the run's
    ``max_num_iterations``. A file made from an EARLIER checkpoint of a longer
    run is ``10000steps_from30000run``, named by the same rule so it cannot be
    mistaken for a run that was configured to stop at 10000.

    The eval-mode token follows it, always: ``evalall`` for a run that trained
    on every photograph, ``evalfrac90`` for one that held 10% out. It comes
    from the exported run's own ``config.yml`` (``trained_eval_token``) when
    the caller has read it, because that records what the run ACTUALLY did and
    the INI may have been edited since; it falls back to the config's value.
    """
    steps = cfg.max_num_iterations if checkpoint_steps is None else checkpoint_steps
    parts = [
        cfg.capture_rel.name,
        run_id,
        "splat",
        cfg.platform_label,
        cfg.env_label,
        f"{steps}steps_from{cfg.max_num_iterations}run",
        trained_eval_token or cfg.eval_token(),
    ]
    if downscale_factor:
        parts.append(f"ds{downscale_factor}")
    parts.append(cfg.resolve_colmap_data_type())
    return "_".join(parts) + ".ply"


def export_command(
    cfg: Dt4agConfig, config_yml: Path, export_dir: Path, filename: str
) -> List[str]:
    return [
        "ns-export", cfg.export_format,
        "--load-config", str(config_yml),
        "--output-dir", str(export_dir),
        "--output-filename", filename,
    ]


def gauss_to_pc_command(cfg: Dt4agConfig, ply: Path, workspace: Path) -> List[str]:
    output = str(ply.parent / ply.stem) + "_3dgs-to-pc.ply"
    return [
        sys.executable, os.path.expanduser(cfg.gauss_to_pc_script),
        "--input_path", str(ply),
        "--transform_path", str(workspace),
        "--output_path", output,
    ]


def host_command(cfg: Dt4agConfig, command: Sequence[str], stage: str) -> List[str]:
    """Apply the config's ``[host]`` limits to one stage's external command.

    ``memory_high`` wraps the command in a transient cgroup v2 scope,
    ``systemd-run --user --scope --quiet -p MemoryHigh=<value>``. That cap
    covers the page cache the command creates as well as its own memory, and
    the cache is what matters on WSL2: every image a stage reads or writes stays
    cached in the Linux VM, which grows into Windows' RAM to hold it and does
    not hand it back while the run continues. At the cap the kernel evicts the
    scope's own cache instead. MemoryHigh throttles and never kills.

    ``process_cpus`` pins ns-process-data, and only that stage, to a CPU list
    with ``taskset -c``. Its ffmpeg downscale otherwise runs on every core and
    fills the cache in seconds.

    With both keys empty the command is returned unchanged, so a config
    without ``[host]`` runs exactly what it always ran. Applied before
    ``run_command`` prints the command, so ``--dry-run`` shows the real line.
    """
    wrapped = list(command)
    if stage == "process" and cfg.process_cpus:
        wrapped = ["taskset", "-c", cfg.process_cpus] + wrapped
    if cfg.memory_high:
        wrapped = [
            "systemd-run", "--user", "--scope", "--quiet",
            "-p", f"MemoryHigh={cfg.memory_high}",
        ] + wrapped
    return wrapped


# --------------------------------------------------------------------------
# artefact inspection
# --------------------------------------------------------------------------

def count_images(images_path: Path) -> List[Path]:
    """Every image under ``images_path``, searched RECURSIVELY.

    Recursion is not incidental. With ``single_camera_per_folder`` the images
    sit in one subdirectory per camera rather than flat in this directory, and
    a non-recursive check reports zero images on a perfectly good dataset.
    """
    return sorted(
        p for p in images_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def selected_images(cfg: Dt4agConfig) -> List[str]:
    """The photographs a run reconstructs, relative to the image directory.

    What a catalog job records as ``selected_images``; ``run_collection``
    compares it to decide whether a capture's image set changed.
    """
    return [p.relative_to(cfg.images_path).as_posix()
            for p in count_images(cfg.images_path) if cfg.is_photograph(p)]


def ini_sections(path: Path) -> dict:
    """A config file's sections as plain strings, as a catalog job's ``config.ini`` holds them."""
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")
    return {section: dict(parser[section]) for section in parser.sections()}


def _link_or_copy(source: Path, destination: Path) -> None:
    """Materialise ``source`` at ``destination`` as cheaply as this OS allows.

    Symlink, then hardlink, then copy. Windows only permits symlinks with
    Developer Mode or elevation, and this pipeline is meant to run there too,
    so a failure to link is expected rather than exceptional.
    """
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        destination.symlink_to(source)
        return
    except (OSError, NotImplementedError):
        pass
    try:
        os.link(source, destination)
        return
    except OSError:
        shutil.copy2(source, destination)


def stage_sfm_inputs(cfg: Dt4agConfig, staged_root: Path) -> List[Path]:
    """Mirror only the photographs into a clean tree for COLMAP and nerfstudio.

    Neither ``colmap automatic_reconstructor`` nor ``ns-process-data images``
    can be told to ignore some of the files under the directory it is given:
    both take everything. A dataset that keeps per-image masks beside its
    photographs, which is what every masking tool writes by default, therefore
    feeds the masks to SfM as if they were photographs.

    On 2026-08-17 that cost a run twice over. COLMAP wasted its time trying to
    register 92 binary masks, and ns-process-data copied them into ``images/``
    interleaved by extension, which broke its ffmpeg downscale sequence and
    ultimately put 15 MP frames through a 6 GB card.

    The relative directory layout is preserved because
    ``single_camera_per_folder`` reads camera grouping from it.
    """
    photographs = [p for p in count_images(cfg.images_path) if cfg.is_photograph(p)]
    if not photographs:
        raise StageError(
            f"no photographs under {cfg.images_path} after applying "
            f"[dataset] image_extensions "
            f"({', '.join(sorted(cfg.image_extensions)) or 'any'}) and "
            f"mask_extensions "
            f"({', '.join(sorted(cfg.mask_extensions)) or 'none'})."
        )
    if staged_root.exists():
        shutil.rmtree(staged_root)
    for photograph in photographs:
        destination = staged_root / photograph.relative_to(cfg.images_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _link_or_copy(photograph, destination)
    # exFAT, which is what an external data drive usually is, supports neither
    # symlinks nor hardlinks, so this is a full copy of the photographs. Say so
    # rather than letting a silent multi-hundred-megabyte write look like a
    # pause. The process stage removes the tree when it is done with it.
    sample = staged_root / photographs[0].relative_to(cfg.images_path)
    if not sample.is_symlink() and sample.stat().st_nlink == 1:
        megabytes = sum(p.stat().st_size for p in photographs) / (1 << 20)
        log(f"sfm input tree    : copied ({megabytes:.0f} MiB); "
            f"{staged_root.parent} supports no links")
    return photographs


def verify_downscale_pyramid(
    workspace: Path, allow_full_resolution: bool = False
) -> List[str]:
    """Prove ns-process-data actually built the downscaled image pyramid.

    ns-process-data downscales with a SINGLE ffmpeg ``image2`` sequence per
    level (``frame_%05d`` plus the suffix of the first copied file, see
    nerfstudio ``process_data/process_data_utils.py``, ``copy_images_list``).
    An image2 sequence stops at the first index it cannot open, and ffmpeg
    still exits 0. So any input set whose file extensions are not uniform, for
    example RGB ``.jpg`` frames interleaved with ``.png`` masks, yields an
    ``images_N/`` directory holding exactly the frames before the first
    extension change, with no error anywhere.

    Nothing downstream notices. nerfstudio's dataparser probes the pyramid by
    testing ONE filename (``nerfstudio_dataparser.py``, ``_get_fname``), so a
    pyramid that is one file deep reads as absent, the auto downscale factor
    collapses to 1, and training runs at native resolution. On 2026-08-17 that
    put 15 MP images through a 6 GB card: it survived to exactly step 3000,
    where splatfacto's ``resolution_schedule`` ends and rasterisation jumps to
    full resolution, and died there with a CUDA OOM that named none of this.

    The check is against ``transforms.json`` rather than a file count, because
    a count cannot tell a mask set apart from a missing frame. Only the frames
    the reconstruction actually references have to resolve.

    Returns the log lines to emit. Raises StageError if any level is partial,
    or if there is no pyramid at all and the images are large enough that
    nerfstudio would silently train at native resolution.
    """
    transforms = workspace / "transforms.json"
    if not transforms.is_file():
        raise StageError(f"{transforms} does not exist; nothing to verify.")
    try:
        meta = json.loads(transforms.read_text())
    except (OSError, ValueError) as exc:
        raise StageError(f"{transforms} could not be read as JSON: {exc}") from exc

    frames = meta.get("frames") or []
    if not frames:
        raise StageError(f"{transforms} lists no frames.")
    names = [Path(frame["file_path"]).name for frame in frames]

    # Longest edge of the registered frames. Per-frame intrinsics win over the
    # top-level ones, matching how the dataparser reads them.
    max_edge = 0
    for frame in frames:
        for key in ("w", "h"):
            value = frame.get(key, meta.get(key))
            if value:
                max_edge = max(max_edge, int(value))

    levels = sorted(
        int(p.name.split("_")[-1])
        for p in workspace.glob("images_*")
        if p.is_dir() and p.name.split("_")[-1].isdigit()
    )

    if not levels:
        if max_edge > MAX_AUTO_RESOLUTION and not allow_full_resolution:
            raise StageError(
                f"no downscaled image directories in {workspace}, and the "
                f"registered frames are {max_edge}px on the longest edge.\n"
                f"  nerfstudio only downscales to <= {MAX_AUTO_RESOLUTION}px "
                f"when a pyramid already exists on disk; with none it trains "
                f"at native resolution,\n"
                f"  which caches every training image on the GPU at full size "
                f"and typically dies mid-run with a CUDA OOM.\n"
                f"  Re-run the process stage with ffmpeg available, or pass "
                f"--allow-full-resolution if that is genuinely what you want."
            )
        return [f"downscale pyramid : none (frames are {max_edge}px, allowed)"]

    lines: List[str] = []
    for level in levels:
        directory = workspace / f"images_{level}"
        present = {p.name for p in directory.iterdir() if p.is_file()}
        missing = [name for name in names if name not in present]
        if missing:
            shown = ", ".join(missing[:3])
            more = f", and {len(missing) - 3} more" if len(missing) > 3 else ""
            suffixes = sorted({Path(name).suffix.lower() for name in names})
            hint = (
                "  The registered frames use a single extension, so the usual "
                "cause is an ffmpeg failure mid-sequence.\n"
                if len(suffixes) == 1
                else f"  The input set mixes extensions ({', '.join(suffixes)}), "
                "which is exactly what breaks ns-process-data's image2 "
                "sequence.\n  Separate them (masks belong in masks/, not "
                "images/) and re-run the process stage.\n"
            )
            raise StageError(
                f"{directory} is missing {len(missing)} of {len(names)} "
                f"registered frames: {shown}{more}.\n"
                f"{hint}"
                f"  A partial pyramid is worse than none: nerfstudio probes it "
                f"with one filename, so it reads as absent and training falls "
                f"back to native resolution."
            )
        lines.append(f"images_{level:<11}: {len(names)}/{len(names)} registered frames present")
    return lines


def _run_dir_time(path: Path) -> float:
    """Best available wall-clock time for a nerfstudio run directory."""
    try:
        return _dt.datetime.strptime(
            path.name, RUN_DIR_TIMESTAMP_FORMAT
        ).timestamp()
    except ValueError:
        return path.stat().st_mtime


def discover_checkpoint(
    method_dir: Path, not_before: Optional[float] = None
) -> Tuple[Path, Path, Path]:
    """Pick the training run to export from: ``(run_dir, config_yml, checkpoint)``.

    Timestamped run directories sort chronologically, so the newest is last.
    "Newest" is not the same as "usable": a crashed ``ns-train`` leaves behind a
    directory holding ``config.yml`` and ``dataparser_transforms.json`` and no
    weights at all, and ``ns-export`` against that dies deep inside the
    checkpoint loader with an unhelpful message. So BOTH a ``config.yml`` and at
    least one checkpoint are required.

    ``not_before`` is a POSIX timestamp. When given, run directories older than
    it are rejected outright. Pass the moment training started, so that a
    training run which crashed without saving weights cannot be papered over by
    exporting some earlier run's checkpoint and calling it a success.
    """
    if not method_dir.is_dir():
        raise StageError(
            f"no training output directory at {method_dir}. ns-train either did "
            f"not run or wrote somewhere else; run the train stage first."
        )
    run_dirs = sorted(p for p in method_dir.iterdir() if p.is_dir())
    if not run_dirs:
        raise StageError(f"no training run directories under {method_dir}")

    usable: List[Tuple[Path, Path]] = []
    stale: List[str] = []
    for path in run_dirs:
        config_yml = path / "config.yml"
        checkpoints = sorted((path / "nerfstudio_models").glob("*.ckpt"))
        detail = (
            f"  {path.name}  config.yml={config_yml.is_file()}  "
            f"checkpoints={len(checkpoints)}"
            + (f"  latest={checkpoints[-1].name}" if checkpoints else "")
        )
        if not (config_yml.is_file() and checkpoints):
            log(detail + "  -> unusable")
            continue
        if not_before is not None and _run_dir_time(path) < not_before - 1:
            log(detail + "  -> predates this run, ignored")
            stale.append(path.name)
            continue
        log(detail + "  -> usable")
        usable.append((path, checkpoints[-1]))

    if not usable:
        extra = ""
        if stale:
            extra = (
                f" Usable but older run directories exist ({', '.join(stale)}); "
                f"they are NOT being exported, because they are not what this "
                f"invocation trained."
            )
        raise StageError(
            f"no run directory under {method_dir} has both a config.yml and a "
            f"checkpoint in nerfstudio_models/. Training did not get far enough "
            f"to save weights; re-run the train stage before exporting.{extra}"
        )

    run_dir, checkpoint = usable[-1]
    return run_dir, run_dir / "config.yml", checkpoint


_CHECKPOINT_RE = re.compile(r"^step-(\d+)\.ckpt$")


def list_checkpoints(run_dir: Path) -> List[Tuple[int, Path]]:
    """Every checkpoint in a run directory as ``(step, path)``, oldest step first.

    The step is the one in the FILE NAME, which nerfstudio writes zero-padded to
    nine digits, so it is exact for a periodic checkpoint (``step-000010000``)
    and one below ``max_num_iterations`` for the final one (``step-000029999``):
    the loop runs steps 0 to N-1 and saves after the last of them.
    """
    found: List[Tuple[int, Path]] = []
    for path in (run_dir / "nerfstudio_models").glob("*.ckpt"):
        match = _CHECKPOINT_RE.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def select_checkpoints(
    checkpoints: Sequence[Tuple[int, Path]], interval: int
) -> List[Tuple[int, Path]]:
    """The checkpoints to export: every multiple of ``interval``, plus the final one.

    ``interval`` 0 selects the final checkpoint only. The final one is always
    included, whether or not it lands on a multiple, because it is the run's
    result and exporting only the intermediates would omit it.
    """
    if not checkpoints:
        return []
    final = checkpoints[-1]
    chosen = [
        c for c in checkpoints[:-1] if interval and c[0] > 0 and c[0] % interval == 0
    ]
    return chosen + [final]


def checkpoint_steps_label(step: int, final_step: int, max_iterations: int) -> int:
    """The ``x`` in ``{x}steps``: the training steps a checkpoint holds.

    A periodic checkpoint is named for the step it was saved at. The FINAL one
    is named one step below ``max_iterations`` (the loop's last step is N-1),
    but it holds all N steps, so it is labelled N and a finished run's export
    reads ``30000steps_from30000run`` rather than ``29999``.
    """
    if step == final_step and step + 1 == max_iterations:
        return max_iterations
    return step


def config_for_step(config_yml: Path, step: int, final_step: int) -> Path:
    """The config ``ns-export`` should load to export ``step``.

    ``ns-export`` has no step option, but it honours ``load_step`` in the run's
    ``config.yml`` (``nerfstudio/utils/eval_utils.py``, ``eval_setup``). The
    final checkpoint needs no change (``load_step: null`` loads the newest); an
    earlier one gets a sibling ``config-step-{step}.yml`` with that one line
    replaced. The original is never modified.
    """
    if step == final_step:
        return config_yml
    text = config_yml.read_text(encoding="utf-8")
    patched, count = re.subn(r"^load_step:.*$", f"load_step: {step}", text, flags=re.MULTILINE)
    if count != 1:
        raise StageError(
            f"{config_yml} has {count} 'load_step:' lines, expected exactly 1, so "
            f"it cannot be pointed at checkpoint step {step}. nerfstudio's config "
            f"format may have changed; export that step by hand."
        )
    target = config_yml.with_name(f"config-step-{step}.yml")
    target.write_text(patched, encoding="utf-8")
    return target


def read_run_eval_token(config_yml: Path) -> Optional[str]:
    """The eval-mode token a training run ACTUALLY used, read from its own config.yml.

    nerfstudio dumps the whole resolved config beside the checkpoints, including
    ``eval_mode``, ``train_split_fraction`` and ``eval_interval``, so the truth
    is on disk whatever the INI said then or says now. None when the file has no
    ``eval_mode`` line (a method with a different dataparser).
    """
    try:
        text = config_yml.read_text(encoding="utf-8")
    except OSError:
        return None
    mode = re.search(r"^\s*eval_mode:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    if not mode:
        return None
    fraction = re.search(r"^\s*train_split_fraction:\s*([0-9.]+)\s*$", text, flags=re.MULTILINE)
    interval = re.search(r"^\s*eval_interval:\s*(\d+)\s*$", text, flags=re.MULTILINE)
    try:
        return eval_token(
            mode.group(1),
            float(fraction.group(1)) if fraction else 0.9,
            int(interval.group(1)) if interval else 8,
        )
    except ValueError:
        return None


def read_ply_vertex_count(path: Path) -> Optional[int]:
    """Vertex count from a PLY header, or None if the header does not say."""
    with path.open("rb") as handle:
        header = handle.read(4096)
    text = header.split(b"end_header", 1)[0].decode("ascii", "replace")
    match = re.search(r"element\s+vertex\s+(\d+)", text)
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------
# prerequisites
# --------------------------------------------------------------------------

# Note the uv case comes FIRST and is spelled out. Running the venv's
# interpreter directly (.venv/bin/python run_pipeline.py) puts the right Python
# on the path but NOT the venv's bin/, so none of the ns-* commands resolve and
# this hint fires. That happened on 2026-08-11 and the old text, which only
# mentioned conda, sent the reader to the fallback environment instead of to
# `uv run`. Keep both paths, uv first, since uv is the default.
_HINT = (
    "Activate an environment that has the pipeline installed.\n"
    "  With uv (the default), run through uv so the venv's bin/ is on PATH:\n"
    "    uv run python pipeline/run_pipeline.py --config <your.ini>\n"
    "  Running .venv/bin/python directly is NOT enough: it gives you the right\n"
    "  interpreter but leaves ns-train, ns-process-data and ns-export off PATH.\n"
    "  COLMAP and ffmpeg are separate binaries that uv does not install. Put\n"
    "  the prefix holding them on PATH:\n"
    "    export PATH=$HOME/opt/colmap-prefix/bin:$PATH\n"
    "  That prefix ships its own python, so after this export a bare 'python'\n"
    "  is COLMAP's, without torch: keep using 'uv run python' or the venv's\n"
    "  full path.\n"
    "  With conda (the fallback):\n"
    "    conda activate ns-l-oci\n"
    "  See pipeline/QUICKSTART.md section 3."
)


def _check_colmap(problems: List[str]) -> None:
    if shutil.which("colmap") is None:
        problems.append(f"'colmap' is not on PATH.\n  {_HINT}")
        return
    # COLMAP 3.12 rejects --version and prints its banner on a bare invocation,
    # so ask for the banner and read the version out of it.
    try:
        proc = subprocess.run(
            ["colmap"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        problems.append(f"'colmap' could not be executed: {exc}\n  {_HINT}")
        return
    output = (proc.stdout or "") + (proc.stderr or "")
    # Kept generic on purpose. The conda-forge build the QUICKSTART recipe
    # installs carries an $ORIGIN-relative RPATH and resolves every library from
    # its own prefix, so this cannot fire for the supported route. A COLMAP the
    # user built or installed some other way still can, and the loader error is
    # otherwise easy to mistake for a missing binary.
    if "error while loading shared libraries" in output:
        problems.append(
            "'colmap' is on PATH but cannot load its shared libraries:\n"
            f"    {output.strip().splitlines()[0] if output.strip() else '(no output)'}\n"
            "  This COLMAP was not installed by the recipe in "
            "pipeline/QUICKSTART.md, which resolves its own libraries.\n"
            f"  {_HINT}"
        )
        return
    match = re.search(r"COLMAP\s+\S+", output)
    log(f"colmap            : {match.group(0) if match else 'present (version not parsed)'}")


def _check_nerfstudio(problems: List[str], commands: Iterable[str]) -> None:
    for name in commands:
        found = shutil.which(name)
        if found is None:
            problems.append(
                f"'{name}' is not on PATH, so nerfstudio is not importable from "
                f"this shell.\n  {_HINT}"
            )
        else:
            log(f"{name:<18}: {found}")


def _check_ffmpeg(problems: List[str]) -> None:
    """ns-process-data shells out to ffmpeg; nerfstudio itself does not check.

    Without ffmpeg the copy still runs and ``transforms.json`` still appears,
    so every existing artefact check passes. What silently does not happen is
    the downscale pyramid, which is what keeps training inside a small card's
    memory. NUC1 shipped without ffmpeg and this is how it was found.
    """
    found = shutil.which("ffmpeg")
    if found is None:
        problems.append(
            "'ffmpeg' is not on PATH. ns-process-data shells out to it to "
            "build the downscaled image\n"
            "  pyramid, and does not check for it: without ffmpeg the stage "
            "still reports success and still\n"
            "  writes transforms.json, but no images_2/4/8 are produced and "
            "training silently runs at native\n"
            f"  resolution.\n  {_HINT}"
        )
    else:
        log(f"{'ffmpeg':<18}: {found}")


#: Compute capability -> the GPU family a user would recognise. Only used to
#: make the unsupported-GPU message readable; the check itself is numeric.
_CUDA_SERIES = {
    50: "Maxwell", 52: "Maxwell", 53: "Maxwell",
    60: "Pascal (GTX 10 series)", 61: "Pascal (GTX 10 series)", 62: "Pascal",
    70: "Volta (V100)", 72: "Xavier", 75: "Turing (RTX 20 / GTX 16 series, T4)",
    80: "Ampere (A100)", 86: "Ampere (RTX 30 series, A10/A40)", 87: "Orin",
    89: "Ada Lovelace (RTX 40 series, L4/L40)",
    90: "Hopper (H100/H200)",
    100: "Blackwell datacenter (B200)", 120: "Blackwell (RTX 50 series)",
}


def _describe_capability(cap: int) -> str:
    series = _CUDA_SERIES.get(cap)
    return f"sm_{cap} ({series})" if series else f"sm_{cap}"


def _gsplat_binary_archs() -> Tuple[Optional[set], bool]:
    """Read the CUDA architectures actually baked into the installed gsplat.

    Deliberately MEASURED, not hardcoded. The set of GPUs this pipeline can run
    on is a property of whichever prebuilt gsplat wheel happens to be installed,
    not of this repository, and it changes the moment that wheel changes. A
    hardcoded list would silently rot into a lie.

    Reads the CUDA cubins embedded in gsplat's compiled extension. Each one is
    an ELF with EI_OSABI 0x33 (ELFOSABI_CUDA) whose low e_flags byte is the
    compute capability it was compiled for.

    Returns (architectures, has_ptx). `architectures` is None when the binary
    could not be located or parsed, in which case the caller MUST NOT block the
    run: an unreadable binary is not evidence of an unsupported GPU. `has_ptx`
    reports whether the fatbin also carries PTX, which the driver can JIT for
    newer architectures; without it the supported set is closed.
    """
    try:
        import gsplat  # noqa: PLC0415
    except Exception:
        return None, False
    root = Path(gsplat.__file__).resolve().parent
    candidates = sorted(root.glob("csrc*.so")) + sorted(root.glob("*.so"))
    if not candidates:
        return None, False
    try:
        blob = candidates[0].read_bytes()
    except OSError:
        return None, False

    import struct  # noqa: PLC0415

    archs = set()
    for match in re.finditer(b"\x7fELF", blob):
        off = match.start()
        if off + 0x34 > len(blob):
            continue
        # EI_CLASS == 2 (64-bit) and EI_OSABI == 0x33 (CUDA)
        if blob[off + 4] != 2 or blob[off + 7] != 0x33:
            continue
        archs.add(struct.unpack_from("<I", blob, off + 0x30)[0] & 0xFF)
    # Fatbin entry kinds: 1 == PTX, 2 == cubin. PTX means forward compatibility.
    has_ptx = False
    for match in re.finditer(b"\x50\xed\x55\xba", blob):
        off = match.start()
        hdr = struct.unpack_from("<H", blob, off + 6)[0] if off + 8 <= len(blob) else 0
        if hdr not in (0x08, 0x10) or off + hdr + 2 > len(blob):
            continue
        if struct.unpack_from("<H", blob, off + hdr)[0] == 1:
            has_ptx = True
            break
    return (archs or None), has_ptx


def _check_gpu_arch(problems: List[str], capability: Tuple[int, int]) -> None:
    """Refuse an unsupported GPU now, rather than cryptically during training.

    Without this the failure lands inside gsplat after COLMAP and
    ns-process-data have already run, which on the development dataset is about
    ten minutes of wasted work and an error that does not name the cause.
    """
    archs, has_ptx = _gsplat_binary_archs()
    if archs is None:
        log("gpu support       : not determined (gsplat binary unreadable), continuing")
        return
    major, minor = capability
    device_cap = major * 10 + minor
    # CUDA binary compatibility: a cubin built for sm_X.y runs on any device
    # sm_X.z where z >= y. It never crosses a major version.
    supported = any(a // 10 == major and a % 10 <= minor for a in archs)
    listed = ", ".join(f"sm_{a}" for a in sorted(archs))
    if supported or has_ptx:
        note = " (+PTX, so newer GPUs can JIT)" if has_ptx else ""
        log(f"gpu support       : {_describe_capability(device_cap)} supported by gsplat [{listed}]{note}")
        return
    # Every capability the embedded cubins actually cover, in hardware order,
    # so the message names the GPUs a reader recognises rather than sm numbers.
    covered = sorted(
        cap
        for cap in _CUDA_SERIES
        if any(a // 10 == cap // 10 and a % 10 <= cap % 10 for a in archs)
    )
    families: List[str] = []
    for cap in covered:
        name = _CUDA_SERIES[cap]
        if name not in families:
            families.append(name)
    problems.append(
        f"this GPU is {_describe_capability(device_cap)}, which the installed "
        f"gsplat cannot run.\n"
        f"  The gsplat wheel embeds code for [{listed}] and carries no PTX, so "
        f"there is no just-in-time fallback\n"
        f"  and the supported set is closed. Supported GPU families:\n"
        f"    {'; '.join(families)}\n"
        f"  This is a property of the prebuilt wheel, not of this repository, "
        f"so it cannot be fixed by configuration.\n"
        f"  See pipeline/QUICKSTART.md, 'Which GPUs work'."
    )


def _check_cuda(problems: List[str]) -> None:
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - environment dependent
        problems.append(
            f"torch could not be imported ({exc}) by {sys.executable}\n"
            f"  (environment {sys.prefix}).\n  {_HINT}"
        )
        return
    if not torch.cuda.is_available():
        problems.append(
            "torch is installed but reports no CUDA device. Training and export "
            "both need a GPU.\n"
            "  Check 'nvidia-smi' reports a driver and a device. torch ships "
            "its own CUDA runtime, so no\n"
            "  system CUDA toolkit is involved."
        )
        return
    capability = torch.cuda.get_device_capability(0)
    log(
        f"cuda              : {torch.cuda.get_device_name(0)}, "
        f"compute {capability[0]}.{capability[1]}, torch {torch.__version__}"
    )
    _check_gpu_arch(problems, capability)


def check_prerequisites(stages: Sequence[str]) -> None:
    """Verify the tools each selected stage needs, before anything long starts.

    Alex's stated assumption is that the conda environment is active. This
    verifies that rather than trusting it, because every failure mode here is
    cheap to detect now and expensive to discover forty minutes into a run.
    """
    log_banner("prerequisites")
    problems: List[str] = []
    if "colmap" in stages:
        _check_colmap(problems)
    needed = []
    if "process" in stages:
        needed.append("ns-process-data")
        _check_ffmpeg(problems)
    if "train" in stages:
        needed.append("ns-train")
    if "export" in stages:
        needed.append("ns-export")
    if needed:
        _check_nerfstudio(problems, needed)
    if {"train", "export"} & set(stages):
        _check_cuda(problems)
    if problems:
        raise StageError(
            "prerequisite check failed:\n\n"
            + "\n\n".join(f"- {p}" for p in problems)
        )
    log("all prerequisites satisfied")


#: The command that proves a memory-capped scope can be created: the same
#: wrapper ``host_command`` uses, around a command that does nothing.
SCOPE_PROBE = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryHigh=64M", "true"]


def _cpu_ids(cpu_list: str) -> set:
    """``0,2-3`` -> ``{0, 2, 3}``. The syntax was validated by the loader."""
    ids = set()
    for part in cpu_list.split(","):
        low, _, high = part.partition("-")
        ids.update(range(int(low), int(high or low) + 1))
    return ids


def _user_memory_delegated() -> Optional[bool]:
    """Does the systemd user manager hand the ``memory`` controller to its scopes?

    Without delegation ``systemd-run --user -p MemoryHigh=...`` still exits 0,
    and the cap silently does nothing. None when the file is not where a
    systemd cgroup v2 host keeps it, in which case only the probe can tell.
    """
    uid = os.getuid() if hasattr(os, "getuid") else None
    if uid is None:
        return None
    control = Path(
        f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.subtree_control"
    )
    try:
        return "memory" in control.read_text().split()
    except OSError:
        return None


def check_host_limits(cfg: Dt4agConfig, stages: Sequence[str]) -> None:
    """Refuse a run whose ``[host]`` limits cannot be applied, before it starts.

    A cap that was asked for and not applied is the dangerous case, so this
    never drops it: it raises with the reason and the two ways out (make the
    scope work, or empty the key). Nothing here runs when both keys are empty.
    """
    if not (cfg.memory_high or (cfg.process_cpus and "process" in stages)):
        return
    log_banner("host limits")
    if cfg.memory_high:
        fix = (
            "  It needs cgroup v2, systemd as PID 1 and a systemd user session "
            "that delegates the memory controller. On WSL2, set systemd=true under "
            "[boot] in /etc/wsl.conf and restart the distro.\n"
            f"  Or remove [host] memory_high from {cfg.source} to run without the "
            "cap; the runner never drops a cap it was asked for."
        )
        try:
            probe = subprocess.run(SCOPE_PROBE, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise StageError(
                f"[host] memory_high = {cfg.memory_high} needs systemd-run, which "
                f"could not run: {exc}\n{fix}"
            ) from exc
        if probe.returncode != 0:
            detail = (probe.stderr or probe.stdout).strip() or "no output"
            raise StageError(
                f"[host] memory_high = {cfg.memory_high}, but a memory-capped "
                f"scope could not be created: `{render(SCOPE_PROBE)}` exited "
                f"{probe.returncode} ({detail[:300]}).\n{fix}"
            )
        if _user_memory_delegated() is False:
            raise StageError(
                f"[host] memory_high = {cfg.memory_high}, but the systemd user "
                f"manager does not delegate the memory controller, so the cap "
                f"would be accepted and then ignored.\n{fix}"
            )
        log(f"memory_high       : {cfg.memory_high} per stage command "
            f"(systemd-run scope works)")
    if cfg.process_cpus and "process" in stages:
        if shutil.which("taskset") is None:
            raise StageError(
                f"[host] process_cpus = {cfg.process_cpus} needs taskset, which is "
                f"not on PATH (Debian and Ubuntu ship it in util-linux)."
            )
        if hasattr(os, "sched_getaffinity"):
            missing = sorted(_cpu_ids(cfg.process_cpus) - os.sched_getaffinity(0))
            if missing:
                raise StageError(
                    f"[host] process_cpus = {cfg.process_cpus} names CPU(s) "
                    f"{', '.join(map(str, missing))}, which this process cannot "
                    f"use. Available: {render_cpu_set(os.sched_getaffinity(0))}."
                )
        log(f"process_cpus      : ns-process-data on CPUs {cfg.process_cpus}")


def render_cpu_set(cpus: Iterable[int]) -> str:
    """``{0, 1, 2, 5}`` -> ``0-2,5``, the form taskset reads."""
    ordered = sorted(cpus)
    parts: List[str] = []
    start = previous = None
    for cpu in ordered + [None]:
        if start is not None and (cpu is None or cpu != previous + 1):
            parts.append(str(start) if start == previous else f"{start}-{previous}")
            start = None
        if cpu is not None and start is None:
            start = cpu
        previous = cpu
    return ",".join(parts)


# --------------------------------------------------------------------------
# argument handling
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Run the reconstruction pipeline from the command line: COLMAP, "
            "ns-process-data, ns-train, ns-export. No Jupyter involved."
        ),
        epilog=(
            "Examples:\n"
            "  python run_pipeline.py --config configs/my-run.ini\n"
            "  python run_pipeline.py --config configs/my-run.ini --dry-run\n"
            "  python run_pipeline.py --config configs/my-run.ini "
            "--from-stage train\n"
            "  python run_pipeline.py --config configs/my-run.ini "
            "--stage train,export --run-id run_260807-01-3120\n"
        ),
    )
    parser.add_argument("--catalog-root", type=Path, default=os.environ.get("PLANT_CATALOG_ROOT"),
                        help="local storage root for portable catalog pointers")
    parser.add_argument("--catalog-root-id", default=os.environ.get("PLANT_CATALOG_ROOT_ID"),
                        help="logical root ID; enables canonical catalog emission")
    parser.add_argument("--catalog-capture-id", default=os.environ.get("PLANT_CATALOG_CAPTURE_ID"),
                        help="stable capture identity, required with --catalog-root-id")
    parser.add_argument("--catalog-hash-artifacts", action="store_true",
                        help="record sha256 for file artifacts (off by default: reads every byte)")
    parser.add_argument(
        "--config",
        help=(
            "path to the INI config. Defaults to $DT4AG_CONFIG, then to "
            "configs/example.ini found by walking up from the working directory."
        ),
    )
    parser.add_argument(
        "--stage",
        action="append",
        metavar="NAME",
        help=(
            "run only these stages: " + "|".join(STAGES) + ". Repeatable, and "
            "comma-separated lists are accepted. Stages always execute in "
            "pipeline order regardless of the order given."
        ),
    )
    parser.add_argument(
        "--from-stage",
        metavar="NAME",
        choices=STAGES,
        help="resume: run this stage and every stage after it.",
    )
    parser.add_argument(
        "--run-id",
        help=(
            "address an existing run instead of deriving a new id from [run]. "
            "Needed when resuming a run whose config leaves date/run_count blank."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the exact commands and the paths they use, execute nothing.",
    )
    parser.add_argument(
        "--allow-viewer-hang",
        action="store_true",
        help=(
            "permit [train] quit_on_train_completion = false. Off by default "
            "because ns-train then keeps its viewer alive after training ends, "
            "which never returns in a non-interactive run."
        ),
    )
    parser.add_argument(
        "--allow-full-resolution",
        action="store_true",
        help=(
            "permit a [process] result with no downscaled image pyramid. Off "
            "by default because nerfstudio then trains at native resolution, "
            "which on a small card dies with a CUDA OOM part-way through the "
            "run. A PARTIAL pyramid is always an error and this does not "
            "override it."
        ),
    )
    return parser


def resolve_stages(
    stage_args: Optional[Sequence[str]], from_stage: Optional[str]
) -> List[str]:
    """Turn ``--stage`` / ``--from-stage`` into the stage list, in run order."""
    if stage_args and from_stage:
        raise SystemExit(
            "error: --stage and --from-stage are mutually exclusive; use one or "
            "the other."
        )
    if from_stage:
        return list(STAGES[STAGES.index(from_stage):])
    if not stage_args:
        return list(STAGES)
    requested = []
    for chunk in stage_args:
        for name in chunk.split(","):
            name = name.strip().lower()
            if not name:
                continue
            if name not in STAGES:
                raise SystemExit(
                    f"error: unknown stage {name!r}; choose from "
                    + ", ".join(STAGES)
                )
            if name not in requested:
                requested.append(name)
    if not requested:
        raise SystemExit("error: --stage was given but named no stage")
    return [name for name in STAGES if name in requested]


def active_stages(cfg: Dt4agConfig, stages: Sequence[str], named: bool = False) -> List[str]:
    """``stages`` without ``mask`` when this config has no masks to generate.

    ``named`` says ``--stage`` asked for it, which is then refused, not dropped.
    """
    if cfg.generates_masks or "mask" not in stages:
        return list(stages)
    if named:
        why = ("the capture supplies its own masks, which win" if cfg.mask_object and cfg.use_masks
               else "it needs [dataset] use_masks = true and [mask] object")
        raise StageError(f"--stage mask has nothing to generate with {cfg.source}: {why}.")
    return [stage for stage in stages if stage != "mask"]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    args.stages = resolve_stages(args.stage, args.from_stage)
    return args


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------

def run_command(command: Sequence[str], label: str, dry_run: bool,
                cwd: Optional[Path] = None, env: Optional[dict] = None) -> None:
    """Run a subprocess, streaming its output, and raise on any failure."""
    line = render(command) if cwd is None else f"(cd {shlex.quote(str(cwd))} && {render(command)})"
    print(f"    $ {line}", flush=True)
    if dry_run:
        return
    started = time.time()
    try:
        if CATALOG_COMMAND_LOG is None:
            completed = subprocess.run(list(command), check=False, cwd=cwd, env=env)
        else:
            # Stream tool output to both the terminal and durable invocation log.
            with CATALOG_COMMAND_LOG.open("a", encoding="utf-8") as stream:
                stream.write("\n$ " + line + "\n")
                stream.flush()
                process = subprocess.Popen(list(command), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, errors="replace", cwd=cwd, env=env)
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        stream.write(line)
                        stream.flush()
                    completed = subprocess.CompletedProcess(command, process.wait())
                except BaseException:
                    # Only the child created above is signaled.
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
                    raise
    except OSError as exc:
        raise StageError(f"{label}: could not execute {command[0]!r}: {exc}") from exc
    elapsed = format_elapsed(time.time() - started)
    if completed.returncode != 0:
        raise StageError(
            f"{label}: exited {completed.returncode} after {elapsed}\n"
            f"  command: {render(command)}"
        )
    log(f"{label}: exit 0 after {elapsed}")


def run_pipeline(cfg: Dt4agConfig, args: argparse.Namespace) -> int:
    stages = active_stages(cfg, args.stages, named=bool(args.stage))
    dry_run = args.dry_run

    if "train" in stages and not cfg.quit_on_train_completion and not args.allow_viewer_hang:
        raise StageError(
            f"[train] quit_on_train_completion is false in {cfg.source}.\n"
            "  ns-train then keeps its viewer running after training finishes and "
            "never exits, which deadlocks a non-interactive run.\n"
            "  Set it to true for command-line runs, or pass --allow-viewer-hang "
            "if you really intend to stop the run by hand."
        )

    job = getattr(args, "catalog_job", None) if not dry_run else None
    if not dry_run:
        check_prerequisites(stages)
        check_host_limits(cfg, stages)
        if "mask" in stages:
            check_samask(cfg)
        if job:
            job.milestone("prereqs_ok")

    run_id = args.run_id or cfg.make_run_id()
    workspace = cfg.colmap_workspace(run_id)
    method_dir = cfg.output_dir(run_id) / cfg.train_method
    if job:
        job.resolved(run_id=run_id, workspace=str(workspace), output_dir=str(cfg.output_dir(run_id)),
                     images_path=str(cfg.images_path), masks_path=str(cfg.masks_path) if cfg.use_masks else None,
                     stages=list(stages), eval_mode=cfg.eval_mode)

    log_banner(f"run {run_id}")
    log(f"config            : {cfg.source}")
    log(f"stages            : {', '.join(stages)}"
        + ("  (dry run, nothing will execute)" if dry_run else ""))
    log(f"images            : {cfg.images_path}")
    if cfg.mask_variant:
        log(f"mask variant      : {cfg.mask_variant}"
            + (f"  ({cfg.masks_path})" if cfg.use_masks else "  (not used)"))
    # What the loader accepted with reservations. Printed here AND written
    # to the run log's note column by append_run_log, so it is on the record
    # and not only on a console nobody kept.
    for line in cfg.notes:
        log(f"note              : {line}")
    log(f"colmap workspace  : {workspace}")
    log(f"training output   : {cfg.output_parent}")
    if cfg.memory_high or cfg.process_cpus:
        log(f"host limits       : "
            + ", ".join(part for part in (
                f"MemoryHigh={cfg.memory_high} per stage" if cfg.memory_high else "",
                f"ns-process-data on CPUs {cfg.process_cpus}" if cfg.process_cpus else "",
            ) if part))

    images = count_images(cfg.images_path)
    if not images:
        raise StageError(
            f"no image files under {cfg.images_path} (searched recursively). "
            f"Check [dataset] images_subpath in {cfg.source}."
        )
    photographs = [p for p in images if cfg.is_photograph(p)]
    camera_dirs = sorted({
        p.parent.relative_to(cfg.images_path).as_posix() for p in photographs
    })
    log(f"images found      : {len(photographs)} in "
        + (f"{len(camera_dirs)} subdirectories" if camera_dirs != ["."] else "one flat directory"))
    if len(photographs) != len(images):
        excluded = len(images) - len(photographs)
        log(f"excluded from sfm : {excluded} file(s) "
            + ("composited into masked images" if cfg.use_masks else "ignored"))
    if not photographs:
        raise StageError(
            f"every image under {cfg.images_path} was excluded by [dataset] "
            f"image_extensions / mask_extensions in {cfg.source}."
        )

    if stages[0] not in ("mask", "colmap") and not workspace.is_dir() and not dry_run:
        raise StageError(
            f"stage '{stages[0]}' needs the COLMAP workspace {workspace}, which "
            f"does not exist.\n"
            "  A run id with a blank [run] date/run_count auto-increments, so "
            "resuming in a second invocation derives a NEW id rather than the "
            "one you meant.\n"
            "  Pass --run-id <existing id>, or pin [run] date and run_count."
        )

    # Masking pre-step. Deliberately BEFORE the stage loop and outside it: it
    # is not a stage, it is what turns this dataset into the masked-image
    # dataset every stage already knows how to consume. Runs whenever masking
    # is on and any stage that reads images is selected, so `--from-stage
    # process` on a workspace whose composites were deleted still works. When the
    # mask stage runs, it follows that stage instead: the masks do not exist yet.
    def composite() -> None:
        if cfg.use_masks and not dry_run and {"colmap", "process"} & set(stages):
            for line in composite_masked_images(cfg):
                log(line)
            if job:
                job.milestone("masks_composited")

    if "mask" not in stages:
        composite()

    # Provenance only: it names what was imaged, never where anything is, and
    # a run is identical with or without it (LAYOUT.md, "Capture metadata").
    capture_meta = read_capture_metadata(cfg.images_path)
    log_extra = {}
    if capture_meta:
        log(f"capture           : {capture_meta.get('capture.object_id', '?')}"
            + (f", imaged {capture_meta['capture.imaging_date']}"
               if capture_meta.get('capture.imaging_date') else "")
            + f"  ({Path(capture_meta['capture.source']).name})")
        log_extra.update({
            "object_id": capture_meta.get("capture.object_id", ""),
            "imaging_date": capture_meta.get("capture.imaging_date", ""),
        })

    # COLMAP's thread count: decided once, here, just before the stages and the
    # run records, so a refusal starts nothing and leaves no record, and the
    # dry run shows the same line. A dry run reports a refusal instead of
    # failing: the figures are a snapshot and the real run reads them again.
    threads: Optional[colmap_threads.ThreadsDecision] = None
    if "colmap" in stages:
        threads = decide_colmap_threads(cfg, photographs)
        for warning in threads.warnings:
            log(f"WARNING           : {warning}")
        log(threads.log_line())
        if threads.refusal:
            if not dry_run:
                raise StageError(threads.refusal)
            log("WARNING           : a real run would refuse to start now: "
                + threads.refusal.replace("\n  ", " "))
        log_extra.update({"colmap_threads": threads.recorded,
                          "colmap_threads_source": threads.source})
        if job:
            job.resolved(colmap_threads=threads.recorded,
                         colmap_threads_source=threads.source)

    # What training keeps and what export will export, with the interval
    # `auto` resolved, so a dry run shows it before anything runs.
    if {"train", "export"} & set(stages):
        log(f"checkpoints       : every {cfg.steps_per_save} steps, "
            f"{'newest only' if cfg.save_only_latest_checkpoint else 'all kept'}; "
            f"checkpoint_interval {cfg.checkpoint_interval_text()}")

    if not dry_run and {"process", "train", "export"} & set(stages):
        nerfstudio_version = detect_nerfstudio_version()
        log(f"nerfstudio version: {nerfstudio_version}")
        log_extra["nerfstudio_version"] = nerfstudio_version

    if not dry_run:
        log(f"run log           : {cfg.append_run_log(run_id, **log_extra)}")
        # Freeze the config beside the log row, for the same reason the row is
        # written here: both state what this run STARTED with. The log names
        # the config file, this preserves what was in it, and gitignored
        # configs have no other record. Never fatal: a reconstruction that
        # cannot be archived is still a reconstruction.
        try:
            log(f"config archive    : "
                f"{cfg.archive_run_config(run_id, stages=','.join(stages), **log_extra)}")
        except OSError as exc:
            log(f"config archive    : FAILED ({exc}); the run continues")

    overall_start = time.time()
    train_started: Optional[float] = None
    effective_downscale: int = cfg.downscale_factor

    for stage in stages:
        stage_start = time.time()
        if job:
            job.start_stage(stage)
        numbered = STAGES if cfg.generates_masks else STAGES[1:]
        log_banner(f"stage {numbered.index(stage) + 1}/{len(numbered)}: {stage}")

        if stage == "mask":
            for line in generate_masks(cfg, dry_run):
                log(line)
            composite()

        elif stage == "colmap":
            if not dry_run:
                workspace.mkdir(parents=True, exist_ok=True)
                if cfg.filters_dataset_files and not cfg.use_masks:
                    staged = sfm_input_path(cfg, workspace)
                    staged_files = stage_sfm_inputs(cfg, staged)
                    log(f"sfm input tree    : {staged} ({len(staged_files)} photographs)")
            run_command(host_command(cfg, colmap_command(cfg, workspace, threads), stage),
                        "colmap", dry_run)
            sparse = workspace / "sparse" / "0"
            if not dry_run and not (sparse / "cameras.bin").is_file():
                raise StageError(
                    f"colmap reported success but produced no sparse model at "
                    f"{sparse}. Nothing downstream can use this workspace."
                )

        elif stage == "process":
            # Rebuilt here too, so --from-stage process works on a workspace
            # whose staged tree was cleaned up or never built.
            if not dry_run and cfg.filters_dataset_files and not cfg.use_masks:
                staged = sfm_input_path(cfg, workspace)
                staged_files = stage_sfm_inputs(cfg, staged)
                log(f"sfm input tree    : {staged} ({len(staged_files)} photographs)")
            run_command(host_command(cfg, process_command(cfg, workspace), stage),
                        "ns-process-data", dry_run)
            transforms = workspace / "transforms.json"
            if not dry_run and not transforms.is_file():
                raise StageError(
                    f"ns-process-data reported success but {transforms} does not "
                    f"exist. ns-train has nothing to read."
                )
            if not dry_run:
                log(f"transforms.json   : {transforms.stat().st_size} bytes")
                if job:
                    job.milestone("transforms_ok")
                for line in verify_downscale_pyramid(
                    workspace, allow_full_resolution=args.allow_full_resolution
                ):
                    log(line)
                if job:
                    job.milestone("pyramid_ok")
                # ns-process-data has copied the photographs into images/ and
                # nothing downstream reads the staged tree, so drop it. On a
                # filesystem that supports neither symlinks nor hardlinks it is
                # a full copy of the dataset (exFAT, which is what an external
                # data drive usually is), and leaving one behind per run adds up
                # fast. --from-stage process rebuilds it, so this is not a
                # one-way door.
                staged = sfm_input_path(cfg, workspace)
                if cfg.filters_dataset_files and not cfg.use_masks and staged.is_dir():
                    shutil.rmtree(staged)
                    log(f"sfm input tree    : removed {staged.name} (no longer needed)")

        elif stage == "train":
            if not dry_run and cfg.downscale_factor > 1:
                # nerfstudio does not generate a level that is missing: it just
                # fails to open the images, several minutes in.
                level = workspace / f"images_{cfg.downscale_factor}"
                if not level.is_dir():
                    raise StageError(
                        f"[train] downscale_factor is "
                        f"{cfg.downscale_factor} but {level} does not exist.\n"
                        f"  nerfstudio reads a pinned level straight off disk "
                        f"and does not build a missing one.\n"
                        f"  Re-run the process stage, or set downscale_factor "
                        f"to 0 to let nerfstudio pick from what is there."
                    )
            if not dry_run:
                # Counted from transforms.json, which is what nerfstudio splits,
                # not from the photographs on disk: COLMAP may not register all.
                transforms = workspace / "transforms.json"
                try:
                    registered = len(json.loads(transforms.read_text())["frames"])
                except (OSError, ValueError, KeyError):
                    registered = 0
                if registered:
                    held = held_out_count(
                        cfg.eval_mode, registered, cfg.train_split_fraction, cfg.eval_interval
                    )
                    log(f"training set      : {cfg.eval_token()}: "
                        f"{registered - held} train, {held} held out of {registered}"
                        + (" (every photograph trains; ns-eval then scores fit, not "
                           "generalization)" if cfg.eval_mode == "all" else ""))
                    if cfg.eval_mode != "all" and held == 0:
                        raise StageError(
                            f"[train] eval_mode = {cfg.eval_mode} would hold out 0 of "
                            f"{registered} registered photographs, so ns-eval would "
                            f"crash afterwards. Lower train_split_fraction, or set "
                            f"eval_mode = all to train on every photograph on purpose."
                        )
            train_started = time.time()
            if not dry_run:
                effective_downscale = resolve_downscale_factor(cfg, workspace)
                if job:
                    job.resolved(effective_downscale=effective_downscale)
            log(f"train resolution  : "
                + (f"downscale {cfg.downscale_factor} (pinned)"
                   if cfg.downscale_factor
                   else f"downscale {effective_downscale or '?'} "
                        f"(auto, resolved from the pyramid on disk)"))
            run_command(host_command(cfg, train_command(cfg, workspace), stage), "ns-train", dry_run)

        elif stage == "export":
            if dry_run:
                run_dir = method_dir / "<timestamp>"
                config_yml = run_dir / "config.yml"
            else:
                run_dir, config_yml, checkpoint = discover_checkpoint(
                    method_dir, not_before=train_started
                )
                if job:
                    job.resolved(checkpoint=str(checkpoint), training_config=str(config_yml))
                    job.milestone("checkpoint_found")
                log(f"selected run dir  : {run_dir.name}")
                log(f"config.yml        : {config_yml}")
                log(f"checkpoint        : {checkpoint.name} "
                    f"({checkpoint.stat().st_size} bytes)")
            # Exports go to the configured [paths] exports_dirname, NOT into the
            # training run directory. Until 2026-08-07 this was hardcoded to
            # run_dir / "exports", which made the config key decorative: it was
            # documented, settable, and did nothing. The export filename already
            # carries the run id, so a single flat directory cannot collide and
            # gives one place to find every export.
            export_dir = cfg.exports_dir
            # Export can run without train in the same invocation
            # (--stage export), so resolve it here too rather than relying on
            # the train stage having set it.
            if not dry_run and not effective_downscale:
                effective_downscale = resolve_downscale_factor(cfg, workspace)

            if job:
                job.resolved(effective_downscale=effective_downscale)

            # Which checkpoints to export: the final one always, plus every
            # multiple of [export] checkpoint_interval. A dry run has no run
            # directory to list, so it shows the final export only.
            trained_token: Optional[str] = None
            if dry_run:
                targets = [(None, None, config_yml, True)]
            else:
                trained_token = read_run_eval_token(config_yml)
                if trained_token and trained_token != cfg.eval_token():
                    log(f"WARNING           : this run trained as {trained_token} but "
                        f"the config now says {cfg.eval_token()}; exported files are "
                        f"named by what the run did")
                checkpoints = list_checkpoints(run_dir)
                final_step = checkpoints[-1][0]
                targets = [
                    (
                        step,
                        checkpoint_steps_label(step, final_step, cfg.max_num_iterations),
                        config_for_step(config_yml, step, final_step),
                        step == final_step,
                    )
                    for step, _ in select_checkpoints(checkpoints, cfg.checkpoint_interval)
                ]
                log(f"exporting         : {len(targets)} checkpoint(s), steps "
                    + ", ".join(str(label) for _, label, _, _ in targets)
                    + (f" (every {cfg.checkpoint_interval} plus the final one)"
                       if cfg.checkpoint_interval else " (the final one only)"))
            for step, label, target_config, is_final in targets:
                filename = export_filename(
                    cfg, run_id, effective_downscale, label, trained_token
                )
                ply = export_dir / filename
                run_command(
                    host_command(
                        cfg, export_command(cfg, target_config, export_dir, filename), stage
                    ),
                    "ns-export",
                    dry_run,
                )
                if not dry_run:
                    if job:
                        job.milestone("exported")
                    verify_export(ply, export_dir)
                    if getattr(args, "catalog_job", None):
                        args.catalog_job.artifact(ply, role="gaussian-splat" if cfg.export_3dgs else "point-cloud",
                                                  media_type="application/octet-stream",
                                                  coordinate_frame="raw COLMAP/nerfstudio frame; uncalibrated")
                    # The point-cloud conversion inflates a file about a
                    # thousandfold, so it runs for the final checkpoint only.
                    if cfg.export_3dgs and is_final:
                        run_command(
                            gauss_to_pc_command(cfg, ply, workspace),
                            "gauss_to_pc",
                            dry_run,
                        )

        if not dry_run and getattr(args, "catalog_job", None) and stage in ("colmap", "process", "train"):
            output = cfg.output_dir(run_id) if stage == "train" else workspace
            args.catalog_job.artifact(output, role=stage + "-output", media_type="inode/directory",
                                      coordinate_frame="raw COLMAP/nerfstudio frame; uncalibrated")
        if job:
            if stage in ("colmap", "train"):
                job.milestone("colmap_done" if stage == "colmap" else "trained")
            job.end_stage("completed")
        log(f"stage {stage}: done in {format_elapsed(time.time() - stage_start)}")

    if job and "export" in stages:
        job.milestone("verified")
    log_banner(
        f"pipeline finished in {format_elapsed(time.time() - overall_start)}"
        + (" (dry run)" if dry_run else "")
    )
    return 0


def verify_export(ply: Path, export_dir: Path) -> None:
    """A zero exit status from ns-export is not proof a splat landed on disk."""
    if not ply.is_file():
        listing = (
            sorted(p.name for p in export_dir.iterdir())
            if export_dir.is_dir() else "(no such directory)"
        )
        raise StageError(
            f"ns-export reported success but {ply} does not exist.\n"
            f"  {export_dir} contains: {listing}"
        )
    size = ply.stat().st_size
    if size < MIN_EXPORT_BYTES:
        raise StageError(
            f"{ply} is only {size} bytes, which is a header and no geometry. "
            f"Training almost certainly produced nothing usable."
        )
    vertices = read_ply_vertex_count(ply)
    log(f"exported file     : {ply}")
    log(f"bytes             : {size} ({size / 1024 / 1024:.2f} MiB)")
    log(f"vertices          : {vertices if vertices is not None else 'not stated in header'}")
    if vertices == 0:
        raise StageError(
            f"{ply} declares 0 vertices in its PLY header: the export is empty."
        )


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    global CATALOG_COMMAND_LOG
    catalog = None
    cfg = None
    restore_sigterm = None
    code, error = 1, None
    try:
        if args.catalog_root_id and not args.dry_run:
            if not args.catalog_root or not args.catalog_capture_id:
                raise ConfigError("Catalog emission requires --catalog-root and --catalog-capture-id, so early failures have an explicit destination and identity")
            catalog = CatalogJob(Path(args.catalog_root), args.catalog_root_id, args.catalog_capture_id,
                PIPELINE_DIR.parent, title="JSPS-DT4AG reconstruction", job_type="reconstruction",
                command=render([sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])]),
                config={"stages": list(args.stages), "run_id_override": args.run_id}, selected_images=None,
                hash_artifacts=args.catalog_hash_artifacts)
            args.catalog_job = catalog
            restore_sigterm = _catch_sigterm()
            CATALOG_COMMAND_LOG = catalog.directory / "evidence" / (catalog.id + ".log")
            CATALOG_COMMAND_LOG.parent.mkdir(parents=True, exist_ok=True)
            CATALOG_COMMAND_LOG.touch(exist_ok=False)
            catalog.evidence(CATALOG_COMMAND_LOG, log=True)
            catalog.dependencies()
            catalog.gpu()
        config_path = find_config(args.config)
        cfg = load_config(config_path)
        if catalog:
            catalog.record["config"]["ini"] = ini_sections(cfg.source)
            catalog.record["selected_images"] = selected_images(cfg)
            catalog.capture(source=cfg.images_path, image_count=len(catalog.record["selected_images"]))
            catalog.freeze_config(cfg.source)
            catalog.resolved(config=json.loads(json.dumps(asdict(cfg), default=str)))
            catalog.record["config"]["stages"] = active_stages(cfg, args.stages, named=bool(args.stage))
            catalog.milestone("config_ok")
        code = run_pipeline(cfg, args)
    except StageError as exc:
        error = str(exc)
        print(f"\nPIPELINE FAILED: {exc}", file=sys.stderr)
        code = 1
    except (ConfigError, ValueError) as exc:
        error = str(exc)
        print(f"\nCONFIG ERROR: {exc}", file=sys.stderr)
        code = 2
    except KeyboardInterrupt:
        error = "User interrupted the pipeline"
        print("\ninterrupted", file=sys.stderr)
        code = 130
    except Terminated:
        error = "Terminated by SIGTERM"
        print("\nterminated", file=sys.stderr)
        code = EXIT_TERMINATED
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Restored first: a second SIGTERM during finalization kills as before.
        if restore_sigterm is not None:
            signal.signal(signal.SIGTERM, restore_sigterm)
        if catalog:
            if CATALOG_COMMAND_LOG and error:
                with CATALOG_COMMAND_LOG.open("a", encoding="utf-8") as stream:
                    stream.write("\nPIPELINE FINAL ERROR: " + error + "\n")
            # Existing CSV is invocation evidence, not a claim about final status.
            try:
                if cfg is not None and cfg.run_log.is_file():
                    catalog.evidence(cfg.run_log, log=True)
            finally:
                catalog.finish(code, error)
        CATALOG_COMMAND_LOG = None
    return code


if __name__ == "__main__":
    raise SystemExit(main())
