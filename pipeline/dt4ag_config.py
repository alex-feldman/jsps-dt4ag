"""Configuration loader for the jsps-dt4ag reconstruction pipeline.

Everything the pipeline used to have typed into notebook cells lives in an INI
file instead. This module reads that file, validates it, and exposes the values
as typed attributes.

Why INI and not TOML or YAML: the pipeline environment runs Python 3.10, where
``tomllib`` is not in the standard library, and this repository deliberately
carries no third-party configuration dependency. ``configparser`` is stdlib on
every supported Python.

Design rule: fail loudly. A missing key, an unparseable value or a path that
does not exist raises ``ConfigError`` naming both the key and the config file.
The pipeline has a history of silent no-ops (see the rgb-mask defect in the
2026-08-06 inventory); nothing here is allowed to repeat that pattern.

Typical use::

    from dt4ag_config import load_config
    cfg = load_config("../configs/my-run.ini")
    project_id = cfg.make_run_id()

Run ``python dt4ag_config.py <path-to.ini>`` to validate a config from the
shell and print the resolved values, or ``python dt4ag_config.py --schema`` to
print every key it reads, with defaults, allowed values and help, as JSON.
"""

from __future__ import annotations

import csv
import datetime as _dt
import importlib.metadata
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import configparser

__all__ = [
    "ConfigError",
    "Dt4agConfig",
    "load_config",
    "detect_colmap_version",
    "read_capture_metadata",
    "CAPTURE_METADATA_FILENAME",
    "CONFIG_SCHEMA",
    "config_schema",
]


class ConfigError(Exception):
    """Raised for any missing, malformed or unsatisfiable configuration value."""


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


# --------------------------------------------------------------------------
# low-level typed accessors
# --------------------------------------------------------------------------

def _require_section(parser: configparser.ConfigParser, section: str, source: Path) -> None:
    if not parser.has_section(section):
        raise ConfigError(
            f"missing required section [{section}] in config file {source}"
        )


def _get_str(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    source: Path,
    default: Optional[str] = None,
    allow_empty: bool = False,
) -> str:
    _require_section(parser, section, source)
    if not parser.has_option(section, key):
        if default is None:
            raise ConfigError(
                f"missing required key '{key}' in section [{section}] "
                f"of config file {source}"
            )
        return default
    value = parser.get(section, key).strip()
    if not value and not allow_empty:
        if default is None:
            raise ConfigError(
                f"key '{key}' in section [{section}] of config file {source} "
                f"is empty, but a value is required"
            )
        return default
    return value


def _parse_extensions(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    source: Path,
) -> frozenset:
    """Read a comma-separated extension list, normalised to lowercase '.ext'.

    Empty means "no opinion", which for image_extensions is every supported
    image type and for mask_extensions is no masks at all. Accepts 'jpg' and
    '.JPG' alike, because requiring the leading dot is a rule nobody would
    remember and the error would arrive four stages later.
    """
    raw = _get_str(parser, section, key, source, "", allow_empty=True)
    if not raw:
        return frozenset()
    parsed = set()
    for part in raw.replace(",", " ").split():
        ext = part.strip().lower()
        if not ext:
            continue
        parsed.add(ext if ext.startswith(".") else f".{ext}")
    return frozenset(parsed)


#: Filename of the optional per-capture provenance file. INI, not TOML: this
#: environment is Python 3.10 and ``tomllib`` arrived in 3.11, which is the same
#: reason the run config is INI. See ``LAYOUT.md``, "Capture metadata".
CAPTURE_METADATA_FILENAME = "capture.ini"


def read_capture_metadata(images_path: Path) -> Optional[dict]:
    """Read the capture's provenance file, if it has one.

    Describes the physical capture: what was imaged, when, by whom, with what.
    It holds no file paths and affects no behaviour, so a run is identical
    whether or not the file exists. See ``LAYOUT.md``.

    Looked for in the capture directory, which is ``images_path`` itself under
    the pre-2026-08-18 layout and its parent under the current one, where
    photographs live in ``<capture>/images/``. The parent is only consulted when
    ``images_path`` is actually named ``images``; otherwise a file one level up
    describes the COLLECTION, not this capture, and picking it up would attach
    one capture's provenance to all of its siblings.

    Returns a flat dict of ``section.key`` entries plus a derived ``object_id``
    (the capture directory's name when the file does not name one), or None when
    there is no file.

    A file that exists but cannot be parsed raises rather than being skipped: a
    provenance record that silently fails to load is worse than no record, since
    the run still looks fully documented.
    """
    candidates = [images_path / CAPTURE_METADATA_FILENAME]
    if images_path.name == "images":
        candidates.append(images_path.parent / CAPTURE_METADATA_FILENAME)
    for candidate in candidates:
        if not candidate.is_file():
            continue
        parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
        try:
            parser.read(candidate, encoding="utf-8")
        except configparser.Error as exc:
            raise ConfigError(
                f"capture metadata {candidate} could not be parsed: {exc}"
            ) from exc
        meta = {
            f"{section}.{key}": value.strip()
            for section in parser.sections()
            for key, value in parser.items(section)
            if value.strip()
        }
        meta.setdefault("capture.object_id", candidate.parent.name)
        meta["capture.source"] = str(candidate)
        return meta
    return None


def _get_int(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    source: Path,
    default: Optional[int] = None,
) -> int:
    raw = _get_str(
        parser,
        section,
        key,
        source,
        default=None if default is None else str(default),
    )
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(
            f"key '{key}' in section [{section}] of config file {source} "
            f"must be an integer, got {raw!r}"
        ) from exc


def _get_bool(
    parser: configparser.ConfigParser,
    section: str,
    key: str,
    source: Path,
    default: Optional[bool] = None,
) -> bool:
    raw = _get_str(
        parser,
        section,
        key,
        source,
        default=None if default is None else ("true" if default else "false"),
    )
    lowered = raw.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ConfigError(
        f"key '{key}' in section [{section}] of config file {source} "
        f"must be a boolean (true/false), got {raw!r}"
    )


def _archive_stamp() -> str:
    """The ``yymmdd-HHMMSS`` suffix of a config archive file (a seam for tests)."""
    return _dt.datetime.now().strftime("%y%m%d-%H%M%S")


# --------------------------------------------------------------------------
# train/eval split: which photographs a run trained on
# --------------------------------------------------------------------------

#: nerfstudio's dataparser `--eval-mode` values this pipeline exposes. `filename`
#: is deliberately absent: it needs photographs renamed to contain "train" or
#: "eval", which the pipeline's staging would have to know about.
EVAL_MODES = ("fraction", "interval", "all")

#: nerfstudio `--vis` values this pipeline exposes. `viewer` is nerfstudio's own
#: default and is what a run did before this key existed, so it adds no flag.
#: `wandb` and `viewer_legacy` are absent: neither is needed here and `wandb`
#: needs an account.
VIS_MODES = ("viewer", "viewer+tensorboard", "tensorboard")

#: Intermediate export cadence that ``[export] checkpoint_interval = auto`` uses
#: when every checkpoint is kept (``save_only_latest_checkpoint = false``): a
#: 30,000-step run exports at its midpoint and its final step. A value of zero
#: remains available for final-only export.
DEFAULT_CHECKPOINT_INTERVAL = 15000

#: The ``[export] checkpoint_interval`` value that is its default. It resolves at
#: load time to 0 (final export only) when ``save_only_latest_checkpoint`` is true
#: and to DEFAULT_CHECKPOINT_INTERVAL when it is false, so a step study is the one
#: key ``save_only_latest_checkpoint = false``.
CHECKPOINT_INTERVAL_AUTO = "auto"

#: Default ``[train] save_only_latest_checkpoint``. True keeps only the newest
#: checkpoint (about 740 bytes per gaussian) instead of every one; set it
#: to false for a step study, which ``checkpoint_interval = auto`` then exports.
DEFAULT_SAVE_ONLY_LATEST_CHECKPOINT = True

#: Default checkpoint cadence. With save_only_latest_checkpoint = false, 5000 keeps
#: six checkpoints in a 30,000-step run (the earlier 2500 kept twelve, about twice
#: the disk) and still saves the step that DEFAULT_CHECKPOINT_INTERVAL exports; by
#: default it writes six and keeps only the newest. It must divide any explicit checkpoint_interval.
DEFAULT_STEPS_PER_SAVE = 5000

#: ``[colmap] data_type`` values. ``auto`` is the legacy directory-name heuristic
#: (``Dt4agConfig.resolve_colmap_data_type``).
COLMAP_DATA_TYPES = ("auto", "individual", "video")

#: ``[nerfstudio] scene_type`` values.
SCENE_TYPES = ("images", "video")

#: Sections every config must carry. ``[host]`` is optional and absent here.
REQUIRED_SECTIONS = ("paths", "dataset", "run", "colmap", "nerfstudio", "train", "export")

#: The keys ``[host]`` knows. Any other key there is refused at load.
HOST_KEYS = ("memory_high", "process_cpus")


def eval_token(mode: str, fraction: float = 0.9, interval: int = 8) -> str:
    """The filename-safe name of an eval mode: ``evalall``, ``evalfrac90``, ``evalint8``.

    Written into every export filename, because two runs of one COLMAP workspace
    that differ only in which photographs were held out produce files that
    differ in nothing else, and "which one trained on everything" is not
    recoverable from the bytes. A fraction is written as a percentage, with
    ``p`` for a decimal point (0.925 -> ``evalfrac92p5``) so no two fractions
    share a token.
    """
    if mode == "all":
        return "evalall"
    if mode == "interval":
        return f"evalint{interval}"
    if mode == "fraction":
        return "evalfrac" + f"{fraction * 100:g}".replace(".", "p")
    raise ValueError(f"unknown eval mode {mode!r}")


def held_out_count(mode: str, photographs: int, fraction: float = 0.9, interval: int = 8) -> int:
    """How many photographs nerfstudio's dataparser will hold out, for ``photographs`` frames.

    Mirrors ``nerfstudio/data/utils/dataparsers_utils.py`` (1.1.5):
    ``fraction`` holds out ``N - ceil(N x fraction)``, ``interval`` holds out
    every ``interval``-th frame starting at the first, and ``all`` holds out
    none (it evaluates on the training photographs). The pipeline checks this
    BEFORE training because zero held out with ``fraction`` makes ``ns-eval``
    crash afterwards, and an hour of training should not end there.
    """
    if mode == "all":
        return 0
    if mode == "interval":
        return len(range(0, photographs, interval))
    if mode == "fraction":
        return photographs - math.ceil(photographs * fraction)
    raise ValueError(f"unknown eval mode {mode!r}")


# --------------------------------------------------------------------------
# COLMAP version detection
# --------------------------------------------------------------------------

_VERSION_RE = re.compile(r"COLMAP\s+(\d+)\.(\d+)(?:\.(\d+))?", re.IGNORECASE)


def detect_colmap_version() -> Optional[str]:
    """Return the installed COLMAP version as a compact string, e.g. ``312``.

    Tries ``colmap --version`` first, then the bare ``colmap`` banner, which is
    where COLMAP 3.x prints its version when given no subcommand. Returns
    ``None`` if COLMAP is not on PATH or nothing parseable comes back; callers
    are expected to fall back to the configured value rather than guess.
    """
    if shutil.which("colmap") is None:
        return None
    for argv in (["colmap", "--version"], ["colmap"]):
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        match = _VERSION_RE.search((proc.stdout or "") + "\n" + (proc.stderr or ""))
        if match:
            major, minor, patch = match.group(1), match.group(2), match.group(3)
            return f"{major}{minor}{patch or ''}"
    return None


def detect_nerfstudio_version() -> str:
    """Return the installed Nerfstudio distribution version, or `unknown`.

    Read package metadata from the Python environment running the pipeline.
    The lockfile describes the intended environment, not necessarily the one
    that actually ran this invocation.
    """
    try:
        return importlib.metadata.version("nerfstudio")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# --------------------------------------------------------------------------
# the config object
# --------------------------------------------------------------------------

def _pipeline_commit() -> str:
    """The pipeline's git commit, with ``+dirty`` when the tree has edits.

    Recorded per run because a run otherwise identifies its own code by nothing
    at all. The five 2026-08-18 tomato reconstructions were produced by a
    working tree committed 83 minutes later, so the code behind them is
    identifiable only by timestamp and behaviour, which is not a record.

    ``unknown`` on any failure: no git, no repository, a detached or broken
    checkout. Provenance that refuses to be collected is not a reason to refuse
    a reconstruction.
    """
    repo = Path(__file__).resolve().parent
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        if not head:
            return "unknown"
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return f"{head}+dirty" if dirty else head
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class Dt4agConfig:
    """Resolved, validated pipeline configuration."""

    source: Path

    # [paths]
    data_root: Path
    datasets_dir: Path
    colmap_dir: Path
    outputs_dir: Path
    exports_dir: Path
    derived_dir: Path

    # [dataset]
    images_path: Path
    images_rel: Path
    image_extensions: frozenset
    mask_extensions: frozenset
    masks_path: Path
    masked_images_path: Path
    use_masks: bool
    #: ``[dataset] mask_variant``: which of a capture's mask sets to read.
    #: Empty for ``<capture>/masks/``; ``X`` for ``<capture>/masks_X/``. Also
    #: keys the composite directory, see ``load_config``.
    mask_variant: str

    # [run]
    run_id_prefix: str
    run_date: str
    run_count: str
    colmap_version: str
    run_log: Path

    # [colmap]
    colmap_data_type: str
    colmap_single_camera: int
    colmap_single_camera_per_folder: int
    colmap_dense: int
    colmap_extra_args: str
    #: ``[colmap] num_threads``: ``auto`` (choose from available memory, just
    #: before the colmap stage; ``colmap_threads.py``), ``all`` (COLMAP's
    #: default, one per CPU) or a positive whole number. ``--num_threads`` in
    #: ``extra_args`` wins over it.
    colmap_num_threads: str

    # [nerfstudio]
    scene_type: str
    video_path: str
    skip_colmap: bool
    colmap_model_path: str

    # [train]
    train_method: str
    max_num_iterations: int
    steps_per_save: int
    save_only_latest_checkpoint: bool
    vis: str
    eval_mode: str
    train_split_fraction: float
    eval_interval: int
    downscale_factor: int
    use_scale_regularization: bool
    background_color: str
    quit_on_train_completion: bool
    max_log_size: int

    # [export]
    export_format: str
    checkpoint_interval: int
    env_label: str
    platform_label: str
    export_3dgs: bool
    gauss_to_pc_script: str

    # [host]  (optional section; empty values change no command)
    #: ``[host] memory_high``: a cgroup v2 ``MemoryHigh`` for every external
    #: stage command (colmap, ns-process-data, ns-train, ns-export), applied by
    #: wrapping it in ``systemd-run --user --scope``. Empty: no cap.
    memory_high: str = ""
    #: ``[host] process_cpus``: a ``taskset -c`` CPU list for ns-process-data
    #: only. Empty: every CPU.
    process_cpus: str = ""

    # [mask]  (optional section; an empty object generates nothing)
    #: ``[mask] object``: the thing to segment, as words, lowercased. Empty: the
    #: pipeline only uses masks it is given.
    mask_object: str = ""
    mask_score_thresh: float = 0.5
    mask_device: str = "cpu"
    samask_dir: Optional[Path] = None
    #: True when the ``mask`` stage makes this run's masks: ``use_masks`` is on,
    #: an object is named and the capture supplies no masks of its own.
    generates_masks: bool = False

    #: True when ``[export] checkpoint_interval`` was ``auto`` (written or
    #: omitted) and ``checkpoint_interval`` holds what it resolved to.
    checkpoint_interval_auto: bool = False

    _resolved_run_id: Optional[str] = field(default=None, repr=False)

    #: Things the loader accepted but wants on the record: one line each, in
    #: the same shape as the ``List[str]`` a stage returns. The runner logs
    #: them and ``append_run_log`` writes them to the run log's ``note``
    #: column, because there is no other warning surface in this pipeline and
    #: a warning that only scrolls past on a console was never recorded.
    notes: List[str] = field(default_factory=list, repr=False)

    # -- derived paths -----------------------------------------------------

    @property
    def capture_rel(self) -> Path:
        """The capture's path relative to the datasets directory.

        Under the canonical layout the photographs live in ``<capture>/images/``
        (``LAYOUT.md``, "The discovery rule"), so ``images_rel`` carries a
        trailing ``images`` component that names a directory INSIDE the capture
        rather than the capture itself. Every other tree is keyed by the
        capture, so that component is dropped here once instead of at each use
        site. ``LAYOUT.md`` calls this ``<collection path…>/<capture>``.

        A non-canonical layout has no such component and ``capture_rel`` is
        ``images_rel`` unchanged, which is what every pre-2026-08-18 collection
        and every explicitly configured ``images_subpath`` gets.
        """
        if self.images_rel.name == "images":
            return self.images_rel.parent
        return self.images_rel

    @property
    def colmap_workspace_parent(self) -> Path:
        """``<colmap_dir>/<capture_rel>``, the per-capture COLMAP workspace root."""
        return self.colmap_dir / self.capture_rel

    @property
    def output_parent(self) -> Path:
        """``<outputs_dir>/<capture_rel>``, the per-capture nerfstudio output root."""
        return self.outputs_dir / self.capture_rel

    def colmap_workspace(self, run_id: str) -> Path:
        return self.colmap_workspace_parent / run_id

    def output_dir(self, run_id: str) -> Path:
        return self.output_parent / run_id

    # -- run identity ------------------------------------------------------

    @property
    def filters_dataset_files(self) -> bool:
        """True when the dataset directory holds files SfM must not see.

        When false the pipeline points COLMAP and ns-process-data straight at
        the dataset directory, exactly as it always has. Existing configs set
        neither key, so they take that path and nothing about them changes.
        """
        return bool(self.image_extensions or self.mask_extensions)

    def is_photograph(self, path: Path) -> bool:
        """Is this file one of the photographs the reconstruction is built from?"""
        suffix = path.suffix.lower()
        if self.image_extensions:
            return suffix in self.image_extensions
        return suffix not in self.mask_extensions

    def is_mask(self, path: Path) -> bool:
        return path.suffix.lower() in self.mask_extensions

    @property
    def paired_mask_extensions(self) -> frozenset:
        """The extensions a mask is looked up by: samask writes ``.png``, whatever
        ``mask_extensions`` says about supplied files."""
        return frozenset({GENERATED_MASK_SUFFIX}) if self.generates_masks else self.mask_extensions

    def is_input(self, path: Path) -> bool:
        """Would writing to ``path`` write into the input tree?"""
        return any(_resolves_within(path, tree) for tree in (self.datasets_dir, self.images_path))

    @property
    def generated_masks_root(self) -> Path:
        """Holds a generated set: ``masks/``, ``preview/`` and ``logs/``."""
        return self.masks_path.parent

    def mask_for(self, photograph: Path) -> Optional[Path]:
        """The mask paired with a photograph, or None.

        Pairing is by filename stem at the same position under ``masks_path``.
        Both real layouts fall out of that one rule. In the canonical layout
        ``masks_path`` is the capture's ``masks`` directory, a parallel tree of
        identical shape, which is what a batch segmentation run produces.
        Otherwise ``masks_path`` IS the image directory and the mask is the file
        beside the photograph, which is what a tool writing next to its input
        produces. Which one applies is decided in ``load_config``, not here.

        Anything looser would need a mapping file kept by hand.
        """
        try:
            relative = photograph.relative_to(self.images_path)
        except ValueError:
            relative = Path(photograph.name)
        for extension in sorted(self.paired_mask_extensions):
            candidate = self.masks_path / relative.with_suffix(extension)
            if candidate.is_file():
                return candidate
        return None

    def resolve_colmap_data_type(self) -> str:
        """Return the ``--data_type`` value for ``colmap automatic_reconstructor``.

        ``auto`` reproduces the notebook's original heuristic: a directory whose
        name mentions "frames" came from a video, anything else is treated as
        individual images. Unlike the canonical-layout checks elsewhere in this
        module, which are exact equality against ``images``, this one is a
        SUBSTRING test, and it inspects ONLY the last component of
        ``images_subpath``.

        **Under the canonical layout this cannot infer "video"**, because the
        last component is the literal ``images``. Set ``[colmap] data_type``
        explicitly for an extracted, ordered video-frame sequence. The explicit
        ``video`` value was exercised on such a sequence in October 2026. It is
        passed to COLMAP and does not decode a movie. The separate
        ``[nerfstudio] scene_type = video`` route remains unverified; see
        ``QUICKSTART.md`` and ``ROADMAP.md``.

        The heuristic still fires for a non-canonical ``images_subpath`` ending
        in something like ``capture-a-frames``, which is how the pre-2026-08-18
        collections were named, so it is kept rather than deleted.
        """
        configured = self.colmap_data_type.lower()
        if configured != "auto":
            return configured
        name = self.images_path.name.lower()
        return "video" if "frames" in name else "individual"

    def resolve_colmap_version(self) -> str:
        """``[run] colmap_version`` when set, else the installed COLMAP version.

        Config wins on purpose. This value goes into the run id, and the whole
        point of pinning a run id is to address a workspace produced by an
        earlier run, possibly by an earlier COLMAP. Detecting first would
        silently rewrite the pinned id on a machine that has since upgraded
        COLMAP, and the pipeline would build a new workspace next to the one
        the operator meant to reuse. Leave the key blank for the normal case of
        recording whatever COLMAP is actually installed.
        """
        if self.colmap_version:
            return self.colmap_version
        detected = detect_colmap_version()
        if detected:
            return detected
        if not self.colmap_version:
            raise ConfigError(
                "could not determine the COLMAP version by running 'colmap', and "
                f"key 'colmap_version' in section [run] of config file "
                f"{self.source} is empty. Install COLMAP or set colmap_version "
                "explicitly so the run id records real provenance."
            )
        return self.colmap_version

    def _existing_run_ids(self, date: str) -> List[str]:
        prefix = f"{self.run_id_prefix}_{date}-"
        found: List[str] = []
        for parent in (self.colmap_workspace_parent, self.output_parent):
            if not parent.is_dir():
                continue
            for entry in parent.iterdir():
                if entry.is_dir() and entry.name.startswith(prefix):
                    found.append(entry.name)
        return found

    def next_run_count(self, date: str) -> str:
        """Smallest unused two-digit run counter for ``date`` on this dataset.

        Looks at the COLMAP workspace and nerfstudio output directories for this
        dataset, both of which are named after the run id, and returns one more
        than the highest counter already present.
        """
        prefix = f"{self.run_id_prefix}_{date}-"
        highest = 0
        for name in self._existing_run_ids(date):
            tail = name[len(prefix):]
            counter = tail.split("-", 1)[0]
            if counter.isdigit():
                highest = max(highest, int(counter))
        return f"{highest + 1:02d}"

    def make_run_id(self) -> str:
        """Build (and memoise) the run id: ``<prefix>_<date>-<count>-<colmapver>``.

        Each component comes from config when set and is derived automatically
        when left blank: the date from today's clock, the count by inspecting
        existing output directories, the COLMAP version by invoking ``colmap``.
        """
        if self._resolved_run_id is not None:
            return self._resolved_run_id
        date = self.run_date or _dt.date.today().strftime("%y%m%d")
        count = self.run_count or self.next_run_count(date)
        version = self.resolve_colmap_version()
        self._resolved_run_id = f"{self.run_id_prefix}_{date}-{count}-{version}"
        return self._resolved_run_id

    def eval_token(self) -> str:
        """This config's eval mode as the filename token (``evalall``, ``evalfrac90``)."""
        return eval_token(self.eval_mode, self.train_split_fraction, self.eval_interval)

    # -- config archive ----------------------------------------------------

    @property
    def config_archive_dir(self) -> Path:
        """``<data_root>/configs/runs``, the per-run config archive.

        A sibling of the working-config archive at ``<data_root>/configs/``,
        which holds the current copy of every config; this holds one frozen
        copy per run. Neither is ever read by the pipeline.
        """
        return self.data_root / "configs" / "runs"

    def archive_run_config(self, run_id: str, **extra: object) -> Path:
        """Freeze this run's config at ``<data_root>/configs/runs/<run-id>_<yymmdd-HHMMSS>.ini``.

        One file per INVOCATION, never overwritten. Until 2026-10-05 the name
        was the bare ``<run-id>.ini``, so training a second time on the same
        run id (the standing practice: an ``eval_mode = all`` run and a
        held-out run share one COLMAP workspace, hence one run id) overwrote
        the first training's record. A timestamp cannot collide across the two
        machines the way a counter would. Files written before then keep their
        bare names and are still valid records.

        The config file VERBATIM, plus a ``[run-record]`` section holding what
        resolved only at run time: the run id, the pipeline commit, and the
        paths the config's relative keys expanded to.

        Why this exists. Run configs are gitignored (this repository is public
        and a real config carries absolute paths and dataset names), so nothing
        versions them, and editing one silently rewrites the only account of how
        every earlier run using it was configured. ``run-log.csv`` names the
        config file per run but not its contents. Measured cost is a few KB per
        run against multi-gigabyte outputs.

        **This states INTENT, not outcome.** It is written before the stages
        run, exactly like the run log's row, so a file here means a run started
        with these settings and never that it finished. The incremental,
        milestone-bearing per-run record is v0.3.0's job (``ROADMAP.md``); do
        not grow this into it.

        The archived file stays a runnable config: ``[run-record]`` is an
        unknown section and the loader ignores it. Re-running it derives a NEW
        run id unless ``[run] date`` and ``run_count`` are pinned to the values
        recorded below.

        Never raises. A failure to archive must not kill a reconstruction, so
        the exception is returned as a path-shaped nothing and reported by the
        caller.
        """
        record = {
            "run_id": run_id,
            "archived": _dt.datetime.now().isoformat(timespec="seconds"),
            "config_source": str(self.source),
            "pipeline_commit": _pipeline_commit(),
            "images_path": str(self.images_path),
            "masks_path": str(self.masks_path) if self.use_masks else "",
            "masked_images_path": (
                str(self.masked_images_path) if self.use_masks else ""
            ),
            "colmap_workspace": str(self.colmap_workspace(run_id)),
            "outputs_root": str(self.output_dir(run_id)),
            "exports_dir": str(self.exports_dir),
            "colmap_version": run_id.rsplit("-", 1)[-1],
            "train_method": self.train_method,
            "max_num_iterations": str(self.max_num_iterations),
            "steps_per_save": str(self.steps_per_save),
            "save_only_latest_checkpoint": str(self.save_only_latest_checkpoint).lower(),
            # The integer the export stage used, whatever the file said; the
            # setting says whether it came from `auto` or was written as given.
            "checkpoint_interval": str(self.checkpoint_interval),
            "checkpoint_interval_setting": self.checkpoint_interval_setting(),
            "eval_mode": self.eval_token(),
            "vis": self.vis,
            "downscale_factor": str(self.downscale_factor or "auto"),
            "use_masks": str(self.use_masks).lower(),
            "mask_variant": self.mask_variant,
        }
        # Only for a config that names an object, so an archive of any other
        # config reads as it did before the section existed.
        if self.mask_object and self.use_masks:
            record["mask_source"] = "generated" if self.generates_masks else "supplied"
        # Host limits shape how a run behaved on the machine, not what it
        # computed, so they are recorded only when set: an archive of a config
        # without [host] reads exactly as it did before the section existed.
        if self.memory_high:
            record["memory_high"] = self.memory_high
        if self.process_cpus:
            record["process_cpus"] = self.process_cpus
        record.update({k: str(v) for k, v in extra.items() if v not in (None, "")})

        lines = [
            "",
            "",
            "# ----------------------------------------------------------------",
            "# Appended by the pipeline when this run STARTED. Everything above",
            "# this line is the config file verbatim. See archive_run_config()",
            "# in dt4ag_config.py for why, and <data_root>/configs/ABOUT.md.",
            "# A record here means a run began, never that it finished.",
            "# ----------------------------------------------------------------",
            "[run-record]",
        ]
        width = max(len(k) for k in record)
        lines += [f"{k.ljust(width)} = {v}" for k, v in record.items()]

        self.config_archive_dir.mkdir(parents=True, exist_ok=True)
        body = self.source.read_text(encoding="utf-8") + "\n".join(lines) + "\n"
        stamp = _archive_stamp()
        # Exclusive creation: two invocations inside one second must not
        # overwrite each other, and an overwrite here is the failure this
        # naming exists to prevent. The tail is a counter only in that rare case.
        for attempt in range(1, 100):
            tail = stamp if attempt == 1 else f"{stamp}-{attempt}"
            destination = self.config_archive_dir / f"{run_id}_{tail}.ini"
            try:
                with destination.open("x", encoding="utf-8") as handle:
                    handle.write(body)
            except FileExistsError:
                continue
            return destination
        raise OSError(f"could not find a free archive name for {run_id} at {stamp}")

    # -- run log -----------------------------------------------------------

    def append_run_log(self, run_id: str, **extra: object) -> Path:
        """Append one row describing this run to the CSV run log.

        Dependency-free by design: stdlib ``csv``, header written on creation.
        """
        self.run_log.parent.mkdir(parents=True, exist_ok=True)
        columns = [
            "timestamp",
            "run_id",
            "dataset",
            "images_path",
            "colmap_version",
            "nerfstudio_version",
            "train_method",
            "max_num_iterations",
            "downscale_factor",
            "masks",
            # Keep masks vocabulary stable for run-record verification.
            "mask_variant",
            "eval_mode",
            "vis",
            "object_id",
            "imaging_date",
            "config_file",
            "note",
        ]
        row = {
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            "run_id": run_id,
            "dataset": str(self.images_rel),
            "images_path": str(self.images_path),
            "colmap_version": run_id.rsplit("-", 1)[-1],
            "train_method": self.train_method,
            "max_num_iterations": self.max_num_iterations,
            "downscale_factor": self.downscale_factor or "auto",
            "masks": "used" if self.use_masks else "none",
            "mask_variant": self.mask_variant,
            "eval_mode": self.eval_token(),
            "vis": self.vis,
            "object_id": "",
            "imaging_date": "",
            "config_file": str(self.source),
            "note": "; ".join(self.notes),
        }
        row.update({k: v for k, v in extra.items() if k in columns})
        if self.run_log.exists():
            raw = self.run_log.read_bytes()
            if b"\0" in raw:
                # A run stopped mid-append (for example WSL stopped by Windows)
                # can leave NUL bytes where its row should be, and csv then
                # refuses the whole log, so every later run would fail here.
                # Keep the damaged file, drop only the NUL bytes, say so.
                stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                backup = self.run_log.with_name(f"{self.run_log.name}.nul-{stamp}")
                shutil.copy2(self.run_log, backup)
                cleaned = raw.replace(b"\0", b"")
                if cleaned and not cleaned.endswith(b"\n"):
                    cleaned += b"\n"
                self.run_log.write_bytes(cleaned)
                nul = raw.count(b"\0")
                message = (f"run log held {nul} NUL bytes from an interrupted "
                           f"write; removed them (original kept as {backup.name})")
                print(f"warning: {message}", file=sys.stderr)
                row["note"] = "; ".join(part for part in (row["note"], message) if part)
        is_new = not self.run_log.exists()
        if not is_new:
            # An existing log was written under whatever columns were current
            # then. A row with more fields than its header is a corrupt CSV, so
            # the file has to be reconciled before appending.
            with self.run_log.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            existing = rows[0] if rows else None
            if existing and existing != columns:
                if set(existing) <= set(columns):
                    # Older, narrower header: upgrade the file in place so the
                    # new fields are actually recorded from here on. Old rows
                    # get empty cells for columns that did not exist when they
                    # were written, which is honest: the value was never
                    # captured. A .bak is kept because this rewrites a
                    # provenance record.
                    shutil.copy2(self.run_log, self.run_log.with_suffix(".csv.bak"))
                    with self.run_log.open("w", newline="", encoding="utf-8") as handle:
                        writer = csv.DictWriter(handle, fieldnames=columns)
                        writer.writeheader()
                        for old in rows[1:]:
                            writer.writerow(dict(zip(existing, old)))
                else:
                    # The existing header has columns this version does not
                    # know. Do not rewrite someone else's schema; append under
                    # theirs and drop what does not fit.
                    columns = existing
        with self.run_log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        return self.run_log

    # -- reporting ---------------------------------------------------------

    def checkpoint_interval_setting(self) -> str:
        """``auto`` when ``checkpoint_interval`` was resolved from ``auto``, else ``explicit``."""
        return CHECKPOINT_INTERVAL_AUTO if self.checkpoint_interval_auto else "explicit"

    def checkpoint_interval_text(self) -> str:
        """The interval for a human, e.g. ``15000``, ``(final only)`` or ``auto -> 0 (final only, ...)``."""
        if not self.checkpoint_interval_auto:
            return str(self.checkpoint_interval) if self.checkpoint_interval else "(final only)"
        if self.checkpoint_interval:
            return (f"auto -> {self.checkpoint_interval} "
                    f"(save_only_latest_checkpoint = false)")
        return "auto -> 0 (final only: save_only_latest_checkpoint = true)"

    def describe(self) -> str:
        lines = [
            f"config file        : {self.source}",
            f"data_root          : {self.data_root}",
            f"datasets_dir       : {self.datasets_dir}",
            f"colmap_dir         : {self.colmap_dir}",
            f"outputs_dir        : {self.outputs_dir}",
            f"exports_dir        : {self.exports_dir}",
            f"derived_dir        : {self.derived_dir}",
            f"images_path        : {self.images_path}",
            f"images_rel         : {self.images_rel}",
            f"capture_rel        : {self.capture_rel}",
            f"image_extensions   : "
            f"{', '.join(sorted(self.image_extensions)) or '(any)'}",
            f"mask_extensions    : "
            f"{', '.join(sorted(self.mask_extensions)) or '(none)'}",
            f"masks_path         : "
            f"{self.masks_path if self.masks_path != self.images_path else '(beside the images)'}",
            f"use_masks          : {self.use_masks}",
            f"mask_variant       : {self.mask_variant or '(none: masks/)'}",
            f"mask object        : {self.mask_object or '(none: masks are not generated)'}"
            + (f" -> {'generated by samask' if self.generates_masks else 'not generated'}"
               if self.mask_object else ""),
            f"masked_images      : {self.masked_images_path if self.use_masks else '(not used)'}",
            f"run_id_prefix      : {self.run_id_prefix}",
            f"run_date           : {self.run_date or '(auto: today)'}",
            f"run_count          : {self.run_count or '(auto: increment)'}",
            f"colmap_version     : {self.colmap_version or '(auto: detect)'}",
            f"run_log            : {self.run_log}",
            f"colmap data_type   : {self.colmap_data_type} "
            f"-> {self.resolve_colmap_data_type()}",
            f"colmap num_threads : {self.colmap_num_threads}"
            + (" (auto: chosen from memory just before the colmap stage)"
               if self.colmap_num_threads == "auto" else ""),
            f"scene_type         : {self.scene_type}",
            f"train_method       : {self.train_method}",
            f"max_num_iterations : {self.max_num_iterations}",
            f"steps_per_save     : {self.steps_per_save} "
            f"({'newest only' if self.save_only_latest_checkpoint else 'all kept'})",
            f"eval_mode          : {self.eval_token()}",
            f"vis                : {self.vis}",
            f"checkpoint_interval: {self.checkpoint_interval_text()}",
            f"export_format      : {self.export_format}",
            f"export_3dgs        : {self.export_3dgs}",
            f"memory_high        : {self.memory_high or '(none: no cap)'}",
            f"process_cpus       : {self.process_cpus or '(none: every CPU)'}",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _expand(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(raw)))


def _is_within(candidate: Path, parent: Path) -> bool:
    """Is ``candidate`` at or beneath ``parent``?

    Purely lexical, on purpose: neither path is required to exist yet, which is
    the case that matters here since the destination is created later.
    """
    try:
        candidate.relative_to(parent)
    except ValueError:
        return False
    return True


def _resolves_within(candidate: Path, parent: Path) -> bool:
    """:func:`_is_within`, also after following ``..`` and symlinks.

    For destinations that get written or removed, where the spelling of a path
    says nothing about where it leads. Neither path is required to exist.
    """
    return _is_within(candidate, parent) or _is_within(candidate.resolve(), parent.resolve())


def _validate_mask_variant(value: str, source: Path) -> None:
    """``[dataset] mask_variant`` must be ONE directory name.

    It is a name and never a path, on purpose. The retired ``mask_subpath``
    could point anywhere and so could contradict the layout; a variant only
    ever selects ``<capture>/masks_<variant>/`` beside ``<capture>/masks/``
    and cannot leave the capture. Anything that would climb or descend is
    refused here rather than resolved.
    """
    reason = None
    if "/" in value or "\\" in value:
        reason = "it contains a path separator"
    elif value in (".", ".."):
        reason = "it is a relative-path component, not a name"
    elif Path(value).parts != (value,):
        reason = "it is not a single path segment"
    if reason:
        raise ConfigError(
            f"key 'mask_variant' in section [dataset] of config file {source} "
            f"must be a single directory name, got {value!r}: {reason}.\n"
            f"  A variant X selects '<capture>/masks_X/' beside "
            f"'<capture>/masks/'. It is a name, not a path, so it cannot "
            f"point outside the capture (see pipeline/LAYOUT.md)."
        )


#: The non-numeric values of ``[colmap] num_threads``.
NUM_THREADS_CHOICES = ("auto", "all")


def parse_num_threads(raw: str) -> Optional[str]:
    """``[colmap] num_threads`` normalized: ``auto``, ``all`` or a positive whole number; None when invalid."""
    value = raw.strip().lower()
    if value in NUM_THREADS_CHOICES:
        return value
    if value.isdigit() and int(value) >= 1:
        return str(int(value))
    return None


#: Smallest ``[host] memory_high`` accepted. MemoryHigh never kills; it
#: throttles, so a cap far below what a stage needs does not fail, it makes the
#: stage crawl. Anything under this is a typo (``8M`` for ``8G``), not a choice.
MIN_MEMORY_HIGH_BYTES = 512 * 1024 ** 2

_SIZE_RE = re.compile(r"^([1-9][0-9]*)([KMGT]?)$")
_CPU_LIST_RE = re.compile(r"^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$")


def parse_memory_high(value: str, source: Path) -> str:
    """Validate ``[host] memory_high`` and return it as systemd will read it.

    A positive whole number of bytes with an optional ``K``, ``M``, ``G`` or
    ``T`` suffix (powers of 1024, as systemd reads them). Lowercase suffixes
    are accepted and upper-cased, since systemd itself only knows the
    uppercase ones. Percentages and ``infinity`` are refused: the first depends
    on the machine, the second is the same as leaving the key empty.
    """
    normalised = value.strip().upper()
    match = _SIZE_RE.match(normalised)
    if not match:
        raise ConfigError(
            f"key 'memory_high' in section [host] of config file {source} must "
            f"be a size such as 8G or 6000M (a whole number with an optional K, "
            f"M, G or T suffix), or empty for no cap; got {value!r}"
        )
    number, suffix = int(match.group(1)), match.group(2)
    size = number * 1024 ** " KMGT".index(suffix or " ")
    if size < MIN_MEMORY_HIGH_BYTES:
        raise ConfigError(
            f"key 'memory_high' in section [host] of config file {source} is "
            f"{value!r}, below the 512M minimum. MemoryHigh throttles rather "
            f"than kills, so a cap that small would make every stage crawl; "
            f"use for example 8G"
        )
    return normalised


def parse_cpu_list(value: str, key: str, source: Path) -> str:
    """Validate a ``taskset -c`` CPU list such as ``0,1`` or ``0-3,6``.

    Only the syntax and the order of each range are checked here. Whether the
    CPUs exist is a property of the machine that runs the config, so the runner
    checks that at run time, not the loader.
    """
    normalised = value.replace(" ", "")
    if not _CPU_LIST_RE.match(normalised):
        raise ConfigError(
            f"key '{key}' in section [host] of config file {source} must be a "
            f"CPU list such as 0,1 or 0-3 (as taskset -c reads it), or empty "
            f"for every CPU; got {value!r}"
        )
    for part in normalised.split(","):
        low, _, high = part.partition("-")
        if high and int(high) < int(low):
            raise ConfigError(
                f"key '{key}' in section [host] of config file {source} has the "
                f"range {part!r}, whose end is below its start"
            )
    return normalised


#: Every key of the optional ``[mask]`` section.
MASK_KEYS = ("object", "score_thresh", "device", "samask_dir")
MASK_DEVICES = ("cpu", "cuda")
DEFAULT_MASK_SCORE_THRESH = 0.5
#: What samask writes.
GENERATED_MASK_SUFFIX = ".png"
#: Files that count as a supplied mask when looking for one in ``masks/``.
_MASK_FILE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_MASK_OBJECT_RE = re.compile(r"^[a-z0-9][a-z0-9' -]*$")


def _read_mask_section(parser: configparser.ConfigParser, source: Path) -> dict:
    """``[mask]``, validated. Optional as a whole, and strict about its keys."""
    values = dict(object="", score_thresh=DEFAULT_MASK_SCORE_THRESH, device="cpu", samask_dir=None)
    if not parser.has_section("mask"):
        return values
    where = f"in section [mask] of config file {source}"
    unknown = sorted(set(parser.options("mask")) - set(parser.defaults()) - set(MASK_KEYS))
    if unknown:
        raise ConfigError(
            f"unknown key(s) {', '.join(unknown)} {where}; the section knows "
            f"{', '.join(MASK_KEYS)}"
        )
    name = " ".join(_get_str(parser, "mask", "object", source, "", allow_empty=True).lower().split())
    if name and not _MASK_OBJECT_RE.match(name):
        raise ConfigError(
            f"key 'object' {where} must name the object in English words "
            f"(letters, digits, spaces, hyphens and apostrophes, starting with a "
            f"letter or digit), got {name!r}"
        )
    raw = _get_str(parser, "mask", "score_thresh", source, str(DEFAULT_MASK_SCORE_THRESH))
    try:
        score_thresh = float(raw)
    except ValueError:
        score_thresh = math.nan
    if not 0.0 < score_thresh < 1.0:
        raise ConfigError(
            f"key 'score_thresh' {where} must be a number between 0 and 1, got {raw!r}"
        )
    device = _get_str(parser, "mask", "device", source, "cpu").lower()
    if device not in MASK_DEVICES:
        raise ConfigError(
            f"key 'device' {where} must be one of {', '.join(MASK_DEVICES)}, got {device!r}"
        )
    raw = _get_str(parser, "mask", "samask_dir", source, "", allow_empty=True)
    samask_dir = _expand(raw) if raw else None
    if samask_dir is not None and not samask_dir.is_absolute():
        # Not resolved against the file: run_collection and the run archive copy
        # configs elsewhere, where a relative path would mean another place.
        raise ConfigError(f"key 'samask_dir' {where} must be an absolute path, got {raw!r}")
    return dict(object=name, score_thresh=score_thresh, device=device, samask_dir=samask_dir)


def _generated_set_name(mask: dict) -> str:
    """The directory name of a generated mask set, one per combination of settings.

    Two sets made with different settings must never share a directory, and
    neither may their composites, which are reused by filename alone.
    """
    # The threshold in full: ``:g`` rounds to six digits, which gave two
    # settings one directory.
    return (f"samask-{mask['object'].replace(' ', '_')}-t{mask['score_thresh']}"
            f"-{mask['device']}")


def load_config(path, validate_paths: bool = True) -> Dt4agConfig:
    """Read, validate and return the pipeline configuration.

    Args:
        path: path to the INI file.
        validate_paths: when True (the default) the data root, the datasets
            directory and the dataset image directory must all exist, and a
            missing one raises ``ConfigError``. Set False only for tests or for
            inspecting a config on a machine without the data drive attached.

    Raises:
        ConfigError: for a missing file, a missing section or key, a value of
            the wrong type, or a required path that does not exist.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise ConfigError(f"config file not found: {source}")

    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    try:
        with source.open("r", encoding="utf-8") as handle:
            parser.read_file(handle)
    except configparser.Error as exc:
        raise ConfigError(f"could not parse config file {source}: {exc}") from exc

    for section in REQUIRED_SECTIONS:
        _require_section(parser, section, source)

    # [paths]
    data_root = _expand(_get_str(parser, "paths", "data_root", source))
    if not data_root.is_absolute():
        data_root = (source.parent / data_root).resolve()
    datasets_dir = data_root / _get_str(parser, "paths", "datasets_dirname", source, "datasets")
    colmap_dir = data_root / _get_str(parser, "paths", "colmap_dirname", source, "colmap")
    outputs_dir = data_root / _get_str(parser, "paths", "outputs_dirname", source, "outputs")
    exports_dir = data_root / _get_str(parser, "paths", "exports_dirname", source, "exports")
    derived_dirname = _get_str(parser, "paths", "derived_dirname", source, "derived")
    derived_dir = data_root / derived_dirname

    # [dataset]
    images_rel_raw = _get_str(parser, "dataset", "images_subpath", source)
    images_rel = Path(images_rel_raw)
    if images_rel.is_absolute():
        raise ConfigError(
            f"key 'images_subpath' in section [dataset] of config file {source} "
            f"must be relative to the datasets directory, got the absolute path "
            f"{images_rel}"
        )
    images_path = datasets_dir / images_rel
    # Mirrors Dt4agConfig.capture_rel, which cannot be used yet because the
    # config object is not built until the end of this function. Read its
    # docstring for why the trailing 'images' component is dropped.
    capture_rel = images_rel.parent if images_rel.name == "images" else images_rel

    image_extensions = _parse_extensions(
        parser, "dataset", "image_extensions", source
    )
    mask_extensions = _parse_extensions(
        parser, "dataset", "mask_extensions", source
    )
    overlap = image_extensions & mask_extensions
    if overlap:
        raise ConfigError(
            f"keys 'image_extensions' and 'mask_extensions' in section "
            f"[dataset] of config file {source} both list "
            f"{', '.join(sorted(overlap))}. A file cannot be both a "
            f"photograph and a mask."
        )
    # Where the masks are. Derived from the layout, never configured: the two
    # real arrangements are both expressible as a rule about the capture
    # directory, and a config key that can contradict the filesystem is a second
    # source of truth (LAYOUT.md, "Capture metadata" makes the same argument
    # about paths in provenance files).
    #
    #   canonical : <capture>/images/ beside <capture>/masks/, the parallel tree
    #               a batch segmentation run produces
    #   beside    : masks alongside the photographs, which is what a tool writing
    #               next to its input produces
    #
    # 'masks' is only ever consulted as a sibling of a directory actually named
    # 'images'. Otherwise a directory one level up would belong to the
    # COLLECTION, and one capture's masks would be attached to all its siblings,
    # the same trap read_capture_metadata guards against.
    if _get_str(parser, "dataset", "mask_subpath", source, "", allow_empty=True):
        raise ConfigError(
            f"key 'mask_subpath' in section [dataset] of config file {source} "
            f"was retired in v0.2.0 and is no longer read. Masks are found by "
            f"layout: put them in '<capture>/masks/' beside '<capture>/images/' "
            f"(see pipeline/LAYOUT.md), or leave them alongside the "
            f"photographs. Delete the key once the capture is migrated. To "
            f"choose between several mask sets on one capture, name one with "
            f"'mask_variant' (masks_<variant>/), which is a name and never a "
            f"path.\n"
            f"  (this refuses rather than ignoring the key, because a mask "
            f"directory silently not read is a run that trains against the "
            f"wrong supervision and still exits 0)"
        )
    # A capture may carry several mask sets, as siblings named
    # 'masks_<variant>' beside the default 'masks'. The variant is a NAME and
    # is recorded in the config, so a run stays reproducible from its archived
    # config alone; the alternative of picking a 'masks*' directory
    # automatically is the substring-matching ambiguity images_subpath was
    # introduced to remove (configs/example.ini, images_subpath).
    notes: List[str] = []
    mask_variant = _get_str(
        parser, "dataset", "mask_variant", source, "", allow_empty=True
    )
    if mask_variant:
        _validate_mask_variant(mask_variant, source)
        if images_path.name != "images":
            # The variant only means anything as a sibling of 'images'. On the
            # legacy layout it would be read, validated and then never
            # consulted, which is the silent-no-op property the mask_subpath
            # retirement above exists to prevent.
            raise ConfigError(
                f"key 'mask_variant' in section [dataset] of config file "
                f"{source} is set to {mask_variant!r}, but images_subpath "
                f"{images_rel} does not end in 'images', so masks are looked "
                f"for beside the photographs and no variant directory would "
                f"ever be read.\n"
                f"  A variant selects '<capture>/masks_{mask_variant}/' "
                f"beside '<capture>/images/' and needs the canonical layout "
                f"(see pipeline/LAYOUT.md). Migrate the capture, or delete "
                f"the key."
            )
    masks_dirname = f"masks_{mask_variant}" if mask_variant else "masks"
    canonical_masks = images_path.parent / masks_dirname
    if images_path.name == "images" and canonical_masks.is_dir():
        masks_path = canonical_masks
    else:
        masks_path = images_path

    use_masks = _get_bool(parser, "dataset", "use_masks", source, False)

    # [mask]  Who makes the masks. Supplied masks always win: the stage only
    # fills a gap. A named variant is a supplied set by definition, so a
    # missing one is refused below rather than quietly generated, and so is a
    # capture whose only sets are variants nobody chose between.
    mask = _read_mask_section(parser, source)
    generates_masks = False
    if mask["object"] and not use_masks:
        notes.append(
            f"[mask] object = {mask['object']} is set but use_masks is false, so "
            f"no mask is generated and this run reconstructs the full scene"
        )
    elif mask["object"]:
        if images_path.name == "images":
            variants = [p for p in images_path.parent.glob("masks_*") if p.is_dir()]
            supplied = bool(mask_variant or variants) or any(
                p.is_file() and p.suffix.lower() in _MASK_FILE_SUFFIXES
                for p in canonical_masks.rglob("*")
            )
        else:
            supplied = any(
                p.is_file() and p.suffix.lower() in mask_extensions
                for p in images_path.rglob("*")
            )
        generates_masks = not supplied
        if supplied:
            notes.append(
                f"[mask] object = {mask['object']} was not used: the capture "
                f"supplies its own masks, which win"
            )
        elif mask["samask_dir"] is None:
            raise ConfigError(
                f"key 'samask_dir' in section [mask] of config file {source} is "
                f"empty, but this capture has no masks and object = "
                f"{mask['object']} asks for them to be generated. Set it to the "
                f"samask checkout (see pipeline/MASKING.md)."
            )
        else:
            masks_path = (derived_dir / "masks" / _generated_set_name(mask)
                          / capture_rel / "masks")
            notes.append(
                f"masks generated by samask: object = {mask['object']}, "
                f"score_thresh = {mask['score_thresh']}, device = {mask['device']}"
            )
    if mask_variant and not use_masks:
        # Accepted, but not silently: a variant that is read and then not used
        # is the same shape of trap as an ignored key, only smaller. Goes to
        # the console via the runner and to the run log's note column.
        notes.append(
            f"[dataset] mask_variant = {mask_variant} is set but use_masks is "
            f"false, so masks_{mask_variant}/ is NOT read and this run "
            f"reconstructs the full scene"
        )
    if use_masks and not generates_masks and validate_paths and images_path.name == "images":
        mask_sets = sorted(
            p.name for p in images_path.parent.glob("masks*") if p.is_dir()
        )
        if not mask_variant and len(mask_sets) > 1:
            # Several mask sets and nothing choosing between them. Reading
            # 'masks/' by default would be a guess that exits 0.
            raise ConfigError(
                f"[dataset] use_masks is true in config file {source} and no "
                f"mask_variant is named, but the capture {images_path.parent} "
                f"holds {len(mask_sets)} mask sets: {', '.join(mask_sets)}.\n"
                f"  Name the one this run should use: leave mask_variant "
                f"empty only when 'masks/' is the sole set, or set "
                f"mask_variant = X to read 'masks_X/'. This refuses rather "
                f"than defaulting so that which masks a run used is never a "
                f"guess."
            )
        if masks_path == images_path:
            # A canonical capture with no masks directory of the requested
            # name. Without this the run falls back to looking for masks
            # beside the photographs, finds none, and dies one photograph at
            # a time in the compositing pre-step instead of here.
            others = (
                f" The capture does hold: {', '.join(mask_sets)}."
                if mask_sets else ""
            )
            raise ConfigError(
                f"[dataset] use_masks is true in config file {source}, but the "
                f"capture {images_path.parent} has no '{masks_dirname}' "
                f"directory beside its 'images' directory.{others}\n"
                f"  Under the canonical layout masks live in "
                f"'<capture>/{masks_dirname}/', mirroring '<capture>/images/' "
                f"(see pipeline/LAYOUT.md). Create it, pick an existing set "
                f"with mask_variant, set [mask] object (and no mask_variant) to "
                f"generate one, or set use_masks = false to reconstruct the "
                f"full scene.\n"
                f"  (samask defaults to writing 'masks/'; a variant has to be "
                f"generated with an explicit --masks)"
            )
    if use_masks and not generates_masks and not mask_extensions:
        raise ConfigError(
            f"key 'use_masks' in section [dataset] of config file {source} is "
            f"true but 'mask_extensions' is empty, so no file would ever be "
            f"treated as a mask."
        )

    # Where composited masked images are written: under `derived/`, which is
    # the pipeline's own tree, NOT under `datasets/`, which is input the
    # pipeline never writes to (LAYOUT.md, "Input versus derived"). Composites
    # are rebuildable and run to gigabytes per capture, so putting them inside
    # the one tree you most want to back up was wrong; they were briefly
    # written there in 2026-08-17 and moved out in v0.2.0.
    #
    # One rule, for the default and the override alike:
    #
    #   parent = masked_images_parent_subpath   if set
    #            else <data_root>/<derived_dirname>/masked
    #   parent = parent / <mask_variant>        if a variant is set
    #   result = parent / <capture_rel>
    #
    # so with images_subpath = <collection>/<capture>/images:
    #
    #   composites  -> <data_root>/derived/masked/<collection>/<capture>/
    #   variant X   -> <data_root>/derived/masked/X/<collection>/<capture>/
    #
    # The variant goes in at the masked/ level, NEVER under the capture.
    # composite_masked_images decides whether an existing set can be reused by
    # globbing the capture's composite directory RECURSIVELY (a capture's
    # cameras are subdirectories), and anything it finds that is not one of
    # this run's composites is refused with an instruction to delete the whole
    # directory. A variant nested under the capture would make every default
    # run refuse, and the deletion it prescribes would take every variant
    # with it. As a sibling, no run's glob can see another variant's files.
    #
    # A relative parent is resolved against data_root, not datasets_dir: every
    # default destination it could reasonably name is a sibling of `datasets/`,
    # not a child of it.
    #
    # The old key named the composite directory ITSELF, and it is refused when
    # set for the same reason mask_subpath is: a value silently reinterpreted
    # as a parent would put composites one directory below where the operator
    # said, and a value silently ignored would put them somewhere else again.
    # Empty is accepted, because every config and archived run config written
    # before the rename carries the key empty, and archived configs are
    # promised to stay runnable (configs/README.md).
    if _get_str(parser, "dataset", "masked_images_subpath", source, "", allow_empty=True):
        raise ConfigError(
            f"key 'masked_images_subpath' in section [dataset] of config file "
            f"{source} was renamed to 'masked_images_parent_subpath', and its "
            f"MEANING changed, so it is refused rather than read.\n"
            f"  The old key named the composite directory itself. The new key "
            f"names a PARENT that the pipeline appends to: "
            f"'<parent>/<mask_variant>/<capture_rel>/', where <capture_rel> is "
            f"the capture's path under datasets/ and the variant segment is "
            f"present only when [dataset] mask_variant is set.\n"
            f"  Renaming the key mechanically would move your composites one "
            f"or two directories down. Set masked_images_parent_subpath to "
            f"the directory you want the capture's path appended to, or "
            f"delete the key for the default under '{derived_dirname}/'. An "
            f"empty leftover 'masked_images_subpath =' is tolerated."
        )
    masked_parent_raw = _get_str(
        parser, "dataset", "masked_images_parent_subpath", source, "",
        allow_empty=True,
    )
    if masked_parent_raw:
        masked_parent = Path(masked_parent_raw)
        if not masked_parent.is_absolute():
            masked_parent = data_root / masked_parent
    else:
        masked_parent = data_root / derived_dirname / "masked"
    if mask_variant:
        masked_parent = masked_parent / mask_variant
    elif generates_masks:
        masked_parent = masked_parent / _generated_set_name(mask)
    masked_images_path = masked_parent / capture_rel
    inputs = (datasets_dir, images_path)
    if generates_masks and any(
        _resolves_within(written, tree)
        for written in (masks_path, masks_path.parent / "preview", masks_path.parent / "logs")
        for tree in inputs
    ):
        raise ConfigError(
            f"[paths] derived_dirname in config file {source} puts generated masks "
            f"at {masks_path}, inside the datasets directory {datasets_dir}, which "
            f"is input the pipeline never writes to. Name a directory outside it."
        )
    if use_masks and masked_images_path == images_path:
        raise ConfigError(
            f"'masked_images_parent_subpath' in section [dataset] of config "
            f"file {source} resolves to the image directory itself. "
            f"Compositing would overwrite the source photographs."
        )
    if use_masks and any(_resolves_within(masked_images_path, tree) for tree in inputs):
        raise ConfigError(
            f"'masked_images_parent_subpath' in section [dataset] of config "
            f"file {source} resolves to {masked_images_path}, which is inside the "
            f"datasets directory {datasets_dir}.\n"
            f"  datasets/ is INPUT and the pipeline never writes to it. "
            f"Composited masked images are rebuildable and run to gigabytes "
            f"per capture; they belong under '{derived_dirname}/'. Leave the "
            f"key empty for the default, or name a path outside datasets/. "
            f"See pipeline/LAYOUT.md, 'Input versus derived'.\n"
            f"  (pre-v0.2.0 configs wrote composites into datasets/. Deleting "
            f"this key is the migration)"
        )

    if validate_paths:
        for label, candidate, key in (
            ("data root", data_root, "[paths] data_root"),
            ("datasets directory", datasets_dir, "[paths] datasets_dirname"),
            ("dataset image directory", images_path, "[dataset] images_subpath"),
            # masks_path needs no entry: it is derived, and both branches
            # resolve to a directory already checked above or one whose
            # existence chose the branch.
        ):
            if not candidate.is_dir():
                raise ConfigError(
                    f"{label} does not exist: {candidate}\n"
                    f"  set by {key} in config file {source}\n"
                    f"  (if the data drive is not mounted, mount it; this "
                    f"pipeline will not silently continue with a missing path)"
                )

    # [run]
    run_id_prefix = _get_str(parser, "run", "id_prefix", source, "run")
    run_date = _get_str(parser, "run", "date", source, "", allow_empty=True)
    if run_date and not re.fullmatch(r"\d{6}", run_date):
        raise ConfigError(
            f"key 'date' in section [run] of config file {source} must be six "
            f"digits in yymmdd format or empty for today, got {run_date!r}"
        )
    run_count = _get_str(parser, "run", "run_count", source, "", allow_empty=True)
    if run_count and not run_count.isdigit():
        raise ConfigError(
            f"key 'run_count' in section [run] of config file {source} must be "
            f"digits or empty for auto-increment, got {run_count!r}"
        )
    colmap_version = _get_str(parser, "run", "colmap_version", source, "", allow_empty=True)
    run_log_raw = _get_str(parser, "run", "log_file", source, "run-log.csv")
    run_log = _expand(run_log_raw)
    if not run_log.is_absolute():
        run_log = data_root / run_log

    # [colmap]
    colmap_data_type = _get_str(parser, "colmap", "data_type", source, "auto").lower()
    if colmap_data_type not in COLMAP_DATA_TYPES:
        raise ConfigError(
            f"key 'data_type' in section [colmap] of config file {source} must be "
            f"one of {', '.join(COLMAP_DATA_TYPES)}; got {colmap_data_type!r}"
        )
    colmap_single_camera = _get_int(parser, "colmap", "single_camera", source, 1)
    colmap_single_camera_per_folder = _get_int(
        parser, "colmap", "single_camera_per_folder", source, 1
    )
    colmap_dense = _get_int(parser, "colmap", "dense", source, 0)
    colmap_extra_args = _get_str(parser, "colmap", "extra_args", source, "", allow_empty=True)
    raw_threads = _get_str(parser, "colmap", "num_threads", source, "auto")
    colmap_num_threads = parse_num_threads(raw_threads)
    if colmap_num_threads is None:
        raise ConfigError(
            f"key 'num_threads' in section [colmap] of config file {source} must be "
            f"auto, all or a positive whole number, got {raw_threads!r}"
        )

    # [nerfstudio]
    scene_type = _get_str(parser, "nerfstudio", "scene_type", source, "images").lower()
    if scene_type not in SCENE_TYPES:
        raise ConfigError(
            f"key 'scene_type' in section [nerfstudio] of config file {source} "
            f"must be images or video, got {scene_type!r}"
        )
    video_path = _get_str(parser, "nerfstudio", "video_path", source, "", allow_empty=True)
    if scene_type == "video" and not video_path:
        raise ConfigError(
            f"key 'video_path' in section [nerfstudio] of config file {source} is "
            f"required when scene_type = video"
        )
    skip_colmap = _get_bool(parser, "nerfstudio", "skip_colmap", source, True)
    colmap_model_path = _get_str(
        parser, "nerfstudio", "colmap_model_path", source, "sparse/0"
    )

    # [train]
    train_method = _get_str(parser, "train", "method", source, "splatfacto")
    max_num_iterations = _get_int(parser, "train", "max_num_iterations", source, 30000)
    if max_num_iterations <= 0:
        raise ConfigError(
            f"key 'max_num_iterations' in section [train] of config file {source} "
            f"must be positive, got {max_num_iterations}"
        )
    # Checkpoints are the only way to see a run at an earlier step: resuming
    # from one is NOT possible with nerfstudio 1.1.5 splatfacto (its optimizers
    # are built before the checkpoint replaces the gaussian parameters, so a
    # resume that follows any densification crashes in gsplat's duplicate()),
    # so training once to the largest step count of interest and exporting the
    # checkpoints along the way is how several step counts are compared without
    # retraining. nerfstudio's own default (2000, newest only) throws that away.
    steps_per_save = _get_int(parser, "train", "steps_per_save", source, DEFAULT_STEPS_PER_SAVE)
    if steps_per_save <= 0:
        raise ConfigError(
            f"key 'steps_per_save' in section [train] of config file {source} "
            f"must be positive, got {steps_per_save}"
        )
    # Newest only by default (one checkpoint instead of six); a step study sets
    # it to false, and checkpoint_interval = auto follows. Whether the file
    # wrote it decides how a refusal below explains itself.
    save_only_latest_checkpoint = _get_bool(
        parser, "train", "save_only_latest_checkpoint", source,
        DEFAULT_SAVE_ONLY_LATEST_CHECKPOINT,
    )
    latest_only_written = bool(
        parser.has_option("train", "save_only_latest_checkpoint")
        and parser.get("train", "save_only_latest_checkpoint").strip()
    )
    # Which photographs train, and which are held out for ns-eval. nerfstudio's
    # dataparser decides this at load time and it is NOT a property of the
    # checkpoint, so the pipeline has to say it explicitly to make a run's
    # training set a recorded input. `all` trains on every photograph (and
    # evaluates on those same photographs); the held-out modes are what keep a
    # score meaningful. The standing practice is one `all` run, then one
    # held-out run, on one COLMAP workspace.
    eval_mode = _get_str(parser, "train", "eval_mode", source, "fraction").lower()
    if eval_mode not in EVAL_MODES:
        raise ConfigError(
            f"key 'eval_mode' in section [train] of config file {source} must be "
            f"one of {', '.join(EVAL_MODES)}, got {eval_mode!r}"
        )
    raw_fraction = _get_str(parser, "train", "train_split_fraction", source, "0.9")
    try:
        train_split_fraction = float(raw_fraction)
    except ValueError as exc:
        raise ConfigError(
            f"key 'train_split_fraction' in section [train] of config file {source} "
            f"must be a number, got {raw_fraction!r}"
        ) from exc
    if eval_mode == "fraction" and not 0.0 < train_split_fraction < 1.0:
        raise ConfigError(
            f"key 'train_split_fraction' in section [train] of config file {source} "
            f"must be greater than 0 and less than 1 when eval_mode = fraction, got "
            f"{train_split_fraction}. A fraction of 1.0 holds nothing out and makes "
            f"ns-eval crash; to train on every photograph set eval_mode = all."
        )
    eval_interval = _get_int(parser, "train", "eval_interval", source, 8)
    if eval_mode == "interval" and eval_interval < 2:
        raise ConfigError(
            f"key 'eval_interval' in section [train] of config file {source} must be "
            f"at least 2 when eval_mode = interval, got {eval_interval} (1 would hold "
            f"out every photograph and leave nothing to train on)"
        )
    # 0 means "let nerfstudio choose", which it does by probing the downscale
    # pyramid on disk. Pinning it makes the training resolution a recorded
    # input of the run rather than a property of which files happen to be
    # present, which is what a reconstruction anyone has to reproduce needs.
    downscale_factor = _get_int(parser, "train", "downscale_factor", source, 0)
    if downscale_factor < 0 or (downscale_factor > 1 and downscale_factor & (downscale_factor - 1)):
        raise ConfigError(
            f"key 'downscale_factor' in section [train] of config file {source} "
            f"must be 0 (auto), 1 (native), or a power of two, got "
            f"{downscale_factor}"
        )
    use_scale_regularization = _get_bool(
        parser, "train", "use_scale_regularization", source, True
    )
    background_color = _get_str(parser, "train", "background_color", source, "random")
    quit_on_train_completion = _get_bool(
        parser, "train", "quit_on_train_completion", source, False
    )
    # nerfstudio's `--vis`: where training-time logging goes. `viewer` (default)
    # computes no metric; `viewer+tensorboard` also writes TensorBoard event
    # files (gaussian count, train PSNR, and a mean eval over all held-out
    # images every 1000 steps) into the run directory.
    vis = _get_str(parser, "train", "vis", source, "viewer").lower()
    if vis not in VIS_MODES:
        raise ConfigError(
            f"key 'vis' in section [train] of config file {source} must be "
            f"one of {', '.join(VIS_MODES)}, got {vis!r}"
        )
    max_log_size = _get_int(parser, "train", "max_log_size", source, 0)

    # [export]
    export_format = _get_str(parser, "export", "format", source, "gaussian-splat")
    # Export every checkpoint whose step is a multiple of this, plus the final
    # one; 0 is final-only. `auto` (the default) follows the checkpoints that
    # are kept: 0 when save_only_latest_checkpoint is true, else
    # DEFAULT_CHECKPOINT_INTERVAL. The checkpoints have to exist, so a nonzero
    # interval must divide into what training saves.
    raw_interval = _get_str(
        parser, "export", "checkpoint_interval", source, CHECKPOINT_INTERVAL_AUTO
    )
    checkpoint_interval_auto = raw_interval.lower() == CHECKPOINT_INTERVAL_AUTO
    if checkpoint_interval_auto:
        checkpoint_interval = (
            0 if save_only_latest_checkpoint else DEFAULT_CHECKPOINT_INTERVAL
        )
        if checkpoint_interval % steps_per_save:
            raise ConfigError(
                f"key 'checkpoint_interval' in section [export] of config file "
                f"{source} is auto, which with [train] save_only_latest_checkpoint "
                f"= false exports every {checkpoint_interval} steps, but that is "
                f"not a multiple of [train] steps_per_save = {steps_per_save}; set "
                f"steps_per_save to a divisor of {checkpoint_interval} (such as "
                f"{DEFAULT_STEPS_PER_SAVE}) or set checkpoint_interval to a "
                f"multiple of {steps_per_save}"
            )
    else:
        try:
            checkpoint_interval = int(raw_interval)
        except ValueError as exc:
            raise ConfigError(
                f"key 'checkpoint_interval' in section [export] of config file "
                f"{source} must be auto or a whole number of steps (0 for the "
                f"final checkpoint only), got {raw_interval!r}"
            ) from exc
    if checkpoint_interval < 0:
        raise ConfigError(
            f"key 'checkpoint_interval' in section [export] of config file {source} "
            f"must be 0 (final checkpoint only) or positive, got {checkpoint_interval}"
        )
    if checkpoint_interval:
        if checkpoint_interval % steps_per_save:
            raise ConfigError(
                f"key 'checkpoint_interval' in section [export] of config file "
                f"{source} is {checkpoint_interval}, which is not a multiple of "
                f"[train] steps_per_save = {steps_per_save}; checkpoints exist only "
                f"at multiples of steps_per_save, so some of those exports could "
                f"never be made"
            )
        if save_only_latest_checkpoint:
            message = (
                f"key 'checkpoint_interval' in section [export] of config file "
                f"{source} is {checkpoint_interval}, but [train] "
                f"save_only_latest_checkpoint = true deletes every checkpoint but "
                f"the newest, so there is nothing earlier to export"
            )
            if not latest_only_written:
                message += (
                    f". This config does not set save_only_latest_checkpoint, and "
                    f"it now defaults to true (CHANGELOG, Unreleased: latest-only "
                    f"checkpoints by default). Set [train] "
                    f"save_only_latest_checkpoint = false to keep every checkpoint "
                    f"(a step study), or set checkpoint_interval = auto or 0 to "
                    f"export the final checkpoint only"
                )
            raise ConfigError(message)
    env_label = _get_str(parser, "export", "env_label", source, "env")
    platform_label = _get_str(parser, "export", "platform_label", source, sys.platform)
    export_3dgs = _get_bool(parser, "export", "export_3dgs", source, False)
    gauss_to_pc_script = _get_str(
        parser, "export", "gauss_to_pc_script", source, "", allow_empty=True
    )
    if export_3dgs and not gauss_to_pc_script:
        raise ConfigError(
            f"key 'gauss_to_pc_script' in section [export] of config file {source} "
            f"is required when export_3dgs = true"
        )

    # [host]  Optional as a whole: a config written before it existed has no
    # such section and runs every command exactly as before.
    memory_high = ""
    process_cpus = ""
    if parser.has_section("host"):
        # A new section can afford to refuse what it does not know: a
        # misspelled memory_high would otherwise leave the run uncapped while
        # the config reads as capped.
        unknown = sorted(set(parser.options("host")) - set(parser.defaults())
                         - set(HOST_KEYS))
        if unknown:
            raise ConfigError(
                f"unknown key(s) {', '.join(unknown)} in section [host] of config "
                f"file {source}; the section knows memory_high and process_cpus"
            )
        raw =_get_str(parser, "host", "memory_high", source, "", allow_empty=True)
        if raw:
            memory_high = parse_memory_high(raw, source)
        raw = _get_str(parser, "host", "process_cpus", source, "", allow_empty=True)
        if raw:
            process_cpus = parse_cpu_list(raw, "process_cpus", source)

    return Dt4agConfig(
        source=source,
        data_root=data_root,
        datasets_dir=datasets_dir,
        colmap_dir=colmap_dir,
        outputs_dir=outputs_dir,
        exports_dir=exports_dir,
        derived_dir=derived_dir,
        images_path=images_path,
        images_rel=images_rel,
        image_extensions=image_extensions,
        mask_extensions=mask_extensions,
        masks_path=masks_path,
        masked_images_path=masked_images_path,
        use_masks=use_masks,
        mask_variant=mask_variant,
        notes=notes,
        run_id_prefix=run_id_prefix,
        run_date=run_date,
        run_count=run_count,
        colmap_version=colmap_version,
        run_log=run_log,
        colmap_data_type=colmap_data_type,
        colmap_single_camera=colmap_single_camera,
        colmap_single_camera_per_folder=colmap_single_camera_per_folder,
        colmap_dense=colmap_dense,
        colmap_extra_args=colmap_extra_args,
        colmap_num_threads=colmap_num_threads,
        scene_type=scene_type,
        video_path=video_path,
        skip_colmap=skip_colmap,
        colmap_model_path=colmap_model_path,
        train_method=train_method,
        max_num_iterations=max_num_iterations,
        steps_per_save=steps_per_save,
        save_only_latest_checkpoint=save_only_latest_checkpoint,
        vis=vis,
        eval_mode=eval_mode,
        train_split_fraction=train_split_fraction,
        eval_interval=eval_interval,
        downscale_factor=downscale_factor,
        use_scale_regularization=use_scale_regularization,
        background_color=background_color,
        quit_on_train_completion=quit_on_train_completion,
        max_log_size=max_log_size,
        export_format=export_format,
        checkpoint_interval=checkpoint_interval,
        checkpoint_interval_auto=checkpoint_interval_auto,
        env_label=env_label,
        platform_label=platform_label,
        export_3dgs=export_3dgs,
        gauss_to_pc_script=gauss_to_pc_script,
        memory_high=memory_high,
        process_cpus=process_cpus,
        mask_object=mask["object"],
        mask_score_thresh=mask["score_thresh"],
        mask_device=mask["device"],
        samask_dir=mask["samask_dir"],
        generates_masks=generates_masks,
    )


# --------------------------------------------------------------------------
# exported schema: every key the loader reads, for tools that write configs
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ConfigKey:
    """One key ``load_config`` reads, as a config-writing tool needs to know it.

    ``default`` is the value as it would be written in the INI file, or None
    when the key is required or its default is computed at load
    (``default_note`` then says how). ``kind`` is one of ``text``, ``int``,
    ``float``, ``bool`` and ``choice``; ``choices`` lists a choice key's values.
    The loader stays the authority: ``tests/test_config_schema.py`` fails when
    this table and ``load_config`` disagree about a key, a default or a choice.
    """

    section: str
    key: str
    kind: str = "text"
    default: Optional[str] = ""
    choices: Tuple[str, ...] = ()
    required: bool = False
    default_note: str = ""


def _k(section: str, key: str, kind: str = "text", default: Optional[str] = "", **extra) -> ConfigKey:
    return ConfigKey(section, key, kind, default, **extra)


#: Every key ``load_config`` reads, in the order ``configs/example.ini`` lists
#: them. Help text is not repeated here: ``config_schema`` takes it from the
#: key tables in ``configs/README.md``, which document each key once.
CONFIG_SCHEMA: Tuple[ConfigKey, ...] = (
    _k("paths", "data_root", default=None, required=True),
    _k("paths", "datasets_dirname", default="datasets"),
    _k("paths", "colmap_dirname", default="colmap"),
    _k("paths", "outputs_dirname", default="outputs"),
    _k("paths", "exports_dirname", default="exports"),
    _k("paths", "derived_dirname", default="derived"),
    _k("dataset", "images_subpath", default=None, required=True),
    _k("dataset", "image_extensions"),
    _k("dataset", "mask_extensions"),
    _k("dataset", "mask_variant"),
    _k("dataset", "use_masks", "bool", "false"),
    _k("dataset", "masked_images_parent_subpath"),
    _k("run", "id_prefix", default="run"),
    _k("run", "date"),
    _k("run", "run_count"),
    _k("run", "colmap_version"),
    _k("run", "log_file", default="run-log.csv"),
    _k("colmap", "data_type", "choice", "auto", choices=COLMAP_DATA_TYPES),
    _k("colmap", "single_camera", "int", "1"),
    _k("colmap", "single_camera_per_folder", "int", "1"),
    _k("colmap", "dense", "int", "0"),
    _k("colmap", "extra_args"),
    _k("colmap", "num_threads", default="auto"),
    _k("nerfstudio", "scene_type", "choice", "images", choices=SCENE_TYPES),
    _k("nerfstudio", "video_path"),
    _k("nerfstudio", "skip_colmap", "bool", "true"),
    _k("nerfstudio", "colmap_model_path", default="sparse/0"),
    _k("train", "method", default="splatfacto"),
    _k("train", "max_num_iterations", "int", "30000"),
    _k("train", "steps_per_save", "int", str(DEFAULT_STEPS_PER_SAVE)),
    _k("train", "save_only_latest_checkpoint", "bool",
       "true" if DEFAULT_SAVE_ONLY_LATEST_CHECKPOINT else "false"),
    _k("train", "eval_mode", "choice", "fraction", choices=EVAL_MODES),
    _k("train", "train_split_fraction", "float", "0.9"),
    _k("train", "eval_interval", "int", "8"),
    _k("train", "downscale_factor", "int", "0"),
    _k("train", "vis", "choice", "viewer", choices=VIS_MODES),
    _k("train", "use_scale_regularization", "bool", "true"),
    _k("train", "background_color", default="random"),
    _k("train", "quit_on_train_completion", "bool", "false"),
    _k("train", "max_log_size", "int", "0"),
    _k("export", "format", default="gaussian-splat"),
    # `auto` or a whole number, so "text" like [colmap] num_threads; the loader
    # validates it.
    _k("export", "checkpoint_interval", default=CHECKPOINT_INTERVAL_AUTO),
    _k("export", "env_label", default="env"),
    _k("export", "platform_label", default=None, default_note="the running platform (sys.platform)"),
    _k("export", "export_3dgs", "bool", "false"),
    _k("export", "gauss_to_pc_script"),
    _k("host", "memory_high"),
    _k("host", "process_cpus"),
    _k("mask", "object"),
    _k("mask", "score_thresh", "float", str(DEFAULT_MASK_SCORE_THRESH)),
    _k("mask", "device", "choice", "cpu", choices=MASK_DEVICES),
    _k("mask", "samask_dir"),
)

#: Keys the loader still reads only to refuse them, so no tool should write them.
RETIRED_KEYS: Tuple[Tuple[str, str], ...] = (
    ("dataset", "mask_subpath"),
    ("dataset", "masked_images_subpath"),
)

#: Where the per-key help text lives (one table per section).
CONFIG_README = Path(__file__).resolve().parent / "configs" / "README.md"

_README_SECTION_RE = re.compile(r"^###\s+`\[([a-z_-]+)\]`\s*$")
_README_ROW_RE = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|")


def readme_key_help(readme: Path = CONFIG_README) -> dict:
    """``{(section, key): help}`` from the "Controls" column of ``configs/README.md``.

    Each section's table sits under a ``### `[section]` `` heading, one row per
    key: key, required, default, controls. Returns an empty dict when the file
    is absent (an installed copy without docs), so a schema is still produced.
    """
    if not readme.is_file():
        return {}
    found = {}
    section = None
    for line in readme.read_text(encoding="utf-8").splitlines():
        heading = _README_SECTION_RE.match(line)
        if heading:
            section = heading.group(1)
            continue
        if line.startswith("#"):
            section = None if line.startswith("## ") else section
            continue
        row = _README_ROW_RE.match(line)
        if section and row:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) >= 4:
                found[(section, row.group(1))] = "|".join(cells[3:]).strip()
    return found


def config_schema() -> dict:
    """The config format as JSON-ready data: sections, keys, defaults, choices, help.

    For tools that write configs (``scripts/run-builder/``). ``python
    dt4ag_config.py --schema`` prints it.
    """
    help_text = readme_key_help()
    sections = []
    for key in CONFIG_SCHEMA:
        if not sections or sections[-1]["name"] != key.section:
            sections.append({
                "name": key.section,
                "required": key.section in REQUIRED_SECTIONS,
                "keys": [],
            })
        sections[-1]["keys"].append({
            "key": key.key,
            "kind": key.kind,
            "default": key.default,
            "choices": list(key.choices),
            "required": key.required,
            "default_note": key.default_note,
            "help": help_text.get((key.section, key.key), ""),
        })
    return {
        "schema": "dt4ag-config-schema",
        "version": 1,
        "sections": sections,
        "retired": [list(pair) for pair in RETIRED_KEYS],
    }


def find_config(explicit=None, start=None) -> Path:
    """Locate a config file.

    Order of precedence: the explicit argument, then the ``DT4AG_CONFIG``
    environment variable, then ``configs/example.ini`` found by walking up from
    ``start`` (default: the current working directory). Raises ``ConfigError``
    if nothing is found, rather than returning None for a caller to trip over.
    """
    if explicit:
        return Path(explicit).expanduser()
    from_env = os.environ.get("DT4AG_CONFIG")
    if from_env:
        return Path(from_env).expanduser()
    here = Path(start or Path.cwd()).resolve()
    for candidate_dir in [here, *here.parents]:
        candidate = candidate_dir / "configs" / "example.ini"
        if candidate.is_file():
            return candidate
    raise ConfigError(
        "no config file given, DT4AG_CONFIG is unset, and no configs/example.ini "
        f"was found by walking up from {here}. Pass a path explicitly."
    )


def _main(argv: List[str]) -> int:
    if argv[1:] == ["--schema"]:
        import json
        print(json.dumps(config_schema(), indent=2))
        return 0
    try:
        path = find_config(argv[1] if len(argv) > 1 else None)
        cfg = load_config(path)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 1
    print(cfg.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))
