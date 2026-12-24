"""The ``mask`` stage: ``[mask]`` in the config, and samask driven by the runner.

samask is replaced by a small script in a fake checkout, run as a real
subprocess, so the command, working directory and environment are exercised.
Compositing needs Pillow and is replaced by a recorder. No GPU, no model.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PIPELINE_DIR = Path(__file__).resolve().parent.parent
for entry in (str(PIPELINE_DIR), str(Path(__file__).resolve().parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import colmap_threads  # noqa: E402
import run_collection  # noqa: E402
import run_pipeline  # noqa: E402
from dt4ag_config import ConfigError, load_config  # noqa: E402
from run_pipeline import STAGES, StageError  # noqa: E402
from test_run_pipeline import CONFIG_TEMPLATE  # noqa: E402

FAKE_SAMASK = '''
import argparse, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
for flag in ("images", "masks", "prompt", "score-thresh", "device", "image-extensions", "preview-dir", "log-dir"):
    p.add_argument("--" + flag, required=True)
a = p.parse_args()
with open("calls.jsonl", "a") as stream:
    stream.write(json.dumps(dict(vars(a), cwd=os.getcwd(), pythonpath=os.environ.get("PYTHONPATH"))) + "\\n")
for name in ("samask-runs.jsonl", "../preview/a.png"):
    target = Path(a.masks) / name
    Path(a.masks).mkdir(parents=True, exist_ok=True)
    Path(a.preview_dir).mkdir(parents=True, exist_ok=True)
    with open(target, "a") as stream:
        stream.write("run\\n")
failed = 0
for photo in sorted(Path(a.images).rglob("*.jpg")):
    mask = (Path(a.masks) / photo.relative_to(a.images)).with_suffix(".png")
    mask.parent.mkdir(parents=True, exist_ok=True)
    if mask.exists():
        continue
    if photo.stem.startswith("empty"):
        failed = 1
        continue
    mask.write_bytes(b"new" + b"IEND\\xaeB`\\x82")
sys.exit(failed)
'''

#: Runs the real compositor, but dies halfway through writing the second PNG.
#: ``os._exit`` skips every handler and ``finally``, as a killed process does.
KILLED_COMPOSITOR = '''
import io, os, runpy, sys
from PIL import Image
real, written = Image.Image.save, []
def save(self, target, format=None, **options):
    written.append(target)
    if len(written) < 2:
        return real(self, target, format, **options)
    whole = io.BytesIO()
    real(self, whole, "PNG", **options)
    with open(target, "wb") as handle:
        handle.write(whole.getvalue()[: len(whole.getvalue()) // 2])
    os._exit(137)
Image.Image.save = save
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''


class MaskStageCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.capture = self.root / "datasets" / "plants" / "p1"
        for name in ("cam1/a.jpg", "cam2/b.jpg"):
            self.write(self.capture / "images" / name)
        self.samask = self.root / "samask"
        self.write(self.samask / "01_segmask_sam3_hq.py", FAKE_SAMASK.encode())
        python = self.samask / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)

    @staticmethod
    def write(path, data=b"x"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def config(self, mask="object = Toy  Figure\nsamask_dir = {samask}", dataset="use_masks = true",
               images="plants/p1/images", paths=""):
        path = self.root / "run.ini"
        section = "" if mask is None else "\n[mask]\n" + mask.format(samask=self.samask) + "\n"
        path.write_text(CONFIG_TEMPLATE.format(
            data_root=self.root, images_subpath=images, dataset_extra=dataset, extra_args="",
            skip_colmap="true", train_extra="", host_section=section
        ).replace("[paths]\n", "[paths]\n" + paths + "\n"), encoding="utf-8")
        return load_config(path)

    def calls(self):
        log = self.samask / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def generate(self, cfg, dry_run=False):
        with redirect_stdout(io.StringIO()):
            return run_pipeline.generate_masks(cfg, dry_run)


class TestWhoMakesTheMasks(MaskStageCase):
    def test_no_supplied_masks_means_generated_under_derived(self):
        cfg = self.config()
        self.assertTrue(cfg.generates_masks)
        name = "samask-toy_figure-t0.5-cpu"
        self.assertEqual(cfg.masks_path, self.root / "derived/masks" / name / "plants/p1/masks")
        self.assertEqual(cfg.masked_images_path, self.root / "derived/masked" / name / "plants/p1")
        self.assertIn("generated by samask", cfg.notes[0])

    def test_each_setting_gets_its_own_masks_and_composites(self):
        base = "object = plant\nsamask_dir = {samask}\n"
        found = [self.config(base + extra) for extra in ("", "score_thresh = 0.65", "device = cuda")]
        found.append(self.config("object = leaf\nsamask_dir = {samask}"))
        self.assertEqual(len({c.masks_path for c in found}), 4)
        self.assertEqual(len({c.masked_images_path for c in found}), 4)

    def test_supplied_masks_win_even_when_incomplete(self):
        self.write(self.capture / "masks/cam1/a.png")
        cfg = self.config(dataset="use_masks = true\nmask_extensions = png")
        self.assertFalse(cfg.generates_masks)
        self.assertEqual(cfg.masks_path, self.capture / "masks")
        self.assertIn("supplies its own masks", cfg.notes[0])
        with self.assertRaisesRegex(StageError, "1 of 2 photographs have no mask"):
            run_pipeline.composite_masked_images(cfg)

    def test_masks_beside_the_photographs_win(self):
        self.write(self.root / "datasets/old/a.jpg")
        extra = "use_masks = true\nmask_extensions = png"
        self.assertTrue(self.config(dataset=extra, images="old").generates_masks)
        self.write(self.root / "datasets/old/a.png")
        self.assertFalse(self.config(dataset=extra, images="old").generates_masks)

    def test_an_empty_masks_directory_supplies_nothing(self):
        (self.capture / "masks").mkdir()
        self.assertTrue(self.config().generates_masks)

    def test_variants_are_never_replaced_by_generated_masks(self):
        extra = "use_masks = true\nmask_extensions = png"
        with self.assertRaisesRegex(ConfigError, "masks_leaf"):
            self.config(dataset=extra + "\nmask_variant = leaf")
        self.write(self.capture / "masks_leaf/cam1/a.png")
        with self.assertRaisesRegex(ConfigError, "masks_leaf"):
            self.config(dataset=extra)

    def test_use_masks_false_generates_nothing_and_says_so(self):
        cfg = self.config(dataset="use_masks = false")
        self.assertFalse(cfg.generates_masks)
        self.assertIn("use_masks is false", cfg.notes[0])

    def test_no_object_changes_nothing(self):
        for mask in (None, "object =\ndevice = cuda"):
            cfg = self.config(mask, dataset="")
            self.assertFalse(cfg.generates_masks)
            self.assertEqual(cfg.notes, [])

    def test_bad_values_are_refused(self):
        for text, message in (("objct = plant", "unknown key"), ("object = --masks", "English words"),
                              ("object = ../x", "English words"), ("object = plant\nscore_thresh = 1.5", "between 0 and 1"),
                              ("object = plant\nscore_thresh = nan", "between 0 and 1"),
                              ("object = plant\ndevice = gpu", "cpu, cuda"), ("object = plant", "samask_dir"),
                              ("object = plant\nsamask_dir = ../samask", "absolute path")):
            with self.subTest(text=text), self.assertRaisesRegex(ConfigError, message):
                self.config(text)


class TestGenerateMasks(MaskStageCase):
    def test_runs_samask_in_its_own_directory_and_reuses_the_result(self):
        cfg = self.config()
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/pipeline"}):
            self.generate(cfg)
        (call,) = self.calls()
        self.assertEqual((call["cwd"], call["pythonpath"]), (str(self.samask), None))
        self.assertEqual((call["prompt"], call["score_thresh"], call["device"], call["image_extensions"]),
                         ("toy figure", "0.5", "cpu", ".jpg"))
        derived = str(self.root / "derived")
        for key in ("masks", "preview_dir", "log_dir"):
            self.assertTrue(call[key].startswith(derived), key)
        self.assertEqual(run_pipeline.photographs_without_mask(cfg, run_pipeline._photographs(cfg)), [])
        self.assertIn("reused", self.generate(cfg)[0])
        self.assertEqual(len(self.calls()), 1)

    def test_a_cut_off_mask_and_its_composite_are_replaced(self):
        cfg = self.config()
        self.generate(cfg)
        cut, kept = cfg.masks_path / "cam1/a.png", cfg.masks_path / "cam2/b.png"
        cut.write_bytes(b"half")
        kept_before = kept.stat().st_mtime_ns
        for name in ("cam1/a.png", "cam2/b.png"):
            self.write(cfg.masked_images_path / name)
        self.generate(cfg)
        self.assertTrue(cut.read_bytes().startswith(b"new"))
        self.assertEqual(kept.stat().st_mtime_ns, kept_before)
        self.assertFalse((cfg.masked_images_path / "cam1/a.png").exists())
        self.assertTrue((cfg.masked_images_path / "cam2/b.png").exists())

    def test_a_photograph_without_a_mask_stops_the_run_and_is_named(self):
        self.write(self.capture / "images/cam1/empty1.jpg")
        with self.assertRaisesRegex(StageError, r"1 of 3 photographs without a mask: cam1/empty1.jpg"):
            self.generate(self.config())

    def test_missing_samask_is_refused_only_while_masks_are_needed(self):
        cfg = self.config()
        script = self.samask / "01_segmask_sam3_hq.py"
        self.generate(cfg)
        script.unlink()
        run_pipeline.check_samask(cfg)
        (cfg.masks_path / "cam1/a.png").unlink()
        with self.assertRaisesRegex(StageError, "01_segmask_sam3_hq.py does not exist"):
            run_pipeline.check_samask(cfg)


class TestStageSelection(MaskStageCase):
    def run_main(self, *argv):
        """Exit code, output and the stage commands other than samask."""
        real, commands = run_pipeline.run_command, []

        def fake(command, label, dry_run, **kwargs):
            if label == "samask":
                return real(command, label, dry_run, **kwargs)
            commands.append(label)
            if label == "colmap":
                raise StageError("stop here")

        out = io.StringIO()
        threads = colmap_threads.ThreadsDecision
        with mock.patch.object(run_pipeline, "run_command", fake), \
                mock.patch.object(run_pipeline, "check_prerequisites"), \
                mock.patch.object(run_pipeline, "composite_masked_images",
                                  side_effect=lambda cfg: commands.append("composite") or []), \
                mock.patch.object(run_pipeline, "decide_colmap_threads",
                                  return_value=mock.Mock(spec=threads, warnings=[], refusal=None, recorded="1",
                                                         source="t", log_line=lambda: "", command_args=lambda: [])), \
                redirect_stdout(out), redirect_stderr(out):
            code = run_pipeline.main(["--config", str(self.root / "run.ini"), *argv])
        return code, out.getvalue(), commands

    def test_masks_are_made_then_composited_then_colmap_runs(self):
        self.config()
        code, out, commands = self.run_main()
        self.assertEqual((code, commands), (1, ["composite", "colmap"]))
        self.assertEqual(len(self.calls()), 1)
        self.assertIn("stage 1/5: mask", out)
        archived = next((self.root / "configs/runs").glob("*.ini")).read_text()
        self.assertRegex(archived, r"mask_source\s+= generated")

    def test_stage_mask_alone_makes_masks_and_stops(self):
        self.config()
        self.assertEqual(self.run_main("--stage", "mask")[0::2], (0, []))
        self.assertEqual(len(self.calls()), 1)

    def test_dry_run_prints_the_command_and_writes_nothing(self):
        self.config()
        _, out, _ = self.run_main("--dry-run", "--stage", "mask")
        self.assertIn("--prompt 'toy figure'", out)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "derived").exists())

    def test_a_run_without_generation_keeps_its_four_stages(self):
        self.config(None, dataset="")
        code, out, commands = self.run_main()
        self.assertEqual(commands, ["colmap"])
        self.assertIn("stage 1/4: colmap", out)
        self.assertNotIn("mask,", out)

    def test_naming_the_stage_with_nothing_to_generate_is_refused(self):
        self.config(None, dataset="")
        code, out, _ = self.run_main("--stage", "mask")
        self.assertEqual(code, 1)
        self.assertIn("nothing to generate", out)

    def test_from_colmap_without_masks_points_at_the_mask_stage(self):
        cfg = self.config()
        with self.assertRaisesRegex(StageError, "Run the mask stage first"):
            run_pipeline.composite_masked_images(cfg)

    def test_generated_masks_do_not_make_a_collection_capture_look_changed(self):
        cfg = self.config()
        path = self.root / "run.ini"
        path.write_text(path.read_text().replace("run_count = 03", "run_count ="))
        self.generate(cfg)
        capture = run_collection.Capture(path=self.capture, rel=Path("plants/p1"), capture_id="plants-p1",
                                         images_subpath="plants/p1/images")
        base = run_collection.load_base(self.root / "run.ini")
        run_collection.prepare(capture, base, self.root, "root")
        self.assertIsNone(capture.problem)
        self.assertEqual({p.suffix for p in capture.inputs}, {".jpg"})


class TestOutputsStayOutOfTheInputs(MaskStageCase):
    """``..`` and symlinks are followed before an output is written or removed."""

    SUPPLIED = "use_masks = true\nmask_extensions = png"

    def test_a_derived_dirname_that_climbs_into_datasets_is_refused(self):
        with self.assertRaisesRegex(ConfigError, "inside the datasets directory"):
            self.config(paths="derived_dirname = derived/../datasets")

    def test_a_derived_symlink_into_datasets_is_refused(self):
        (self.root / "derived").symlink_to(self.root / "datasets")
        with self.assertRaisesRegex(ConfigError, "inside the datasets directory"):
            self.config()

    def test_composites_of_supplied_masks_are_held_to_the_same_rule(self):
        self.write(self.capture / "masks/cam1/a.png")
        with self.assertRaisesRegex(ConfigError, "inside the datasets directory"):
            self.config(dataset=self.SUPPLIED + "\nmasked_images_parent_subpath = derived/../datasets/x")

    def test_outputs_in_images_that_datasets_only_links_to_are_refused(self):
        elsewhere = self.root / "drive"
        (self.root / "datasets/plants").rename(elsewhere)
        (self.root / "datasets/plants").symlink_to(elsewhere)
        with self.assertRaisesRegex(ConfigError, "inside the datasets directory"):
            self.config(paths="derived_dirname = drive/p1/images/derived")

    def test_a_linked_camera_folder_stops_the_mask_stage_before_it_touches_anything(self):
        cfg = self.config(dataset=self.SUPPLIED)  # so the .png planted below is no photograph
        cfg.masks_path.mkdir(parents=True)
        (cfg.masks_path / "cam1").symlink_to(self.capture / "images/cam1")
        already_there = self.capture / "images/cam1/a.png"
        self.write(already_there, b"the operator's own file")
        with self.assertRaisesRegex(StageError, "inside the input"):
            self.generate(cfg)
        self.assertEqual(already_there.read_bytes(), b"the operator's own file")
        self.assertEqual(self.calls(), [])

    def test_a_link_at_a_file_samask_names_itself_stops_the_mask_stage(self):
        photograph = self.capture / "images/cam1/a.jpg"
        for name in ("masks/samask-runs.jsonl", "preview/a.png"):
            with self.subTest(name=name):
                shutil.rmtree(self.root / "derived", ignore_errors=True)
                self.write(photograph)
                cfg = self.config()
                link = cfg.generated_masks_root / name
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(photograph)
                with self.assertRaisesRegex(StageError, "inside the input"):
                    self.generate(cfg)
                self.assertEqual(photograph.read_bytes(), b"x")
                self.assertEqual(self.calls(), [])

    def test_a_linked_camera_folder_stops_compositing(self):
        self.write(self.capture / "masks/cam1/a.png")
        self.write(self.capture / "masks/cam2/b.png")
        cfg = self.config(dataset=self.SUPPLIED)
        cfg.masked_images_path.mkdir(parents=True)
        (cfg.masked_images_path / "cam1").symlink_to(self.capture / "images/cam1")
        with mock.patch.object(run_pipeline, "run_command") as run, \
                self.assertRaisesRegex(StageError, "inside the input"):
            run_pipeline.composite_masked_images(cfg)
        run.assert_not_called()


@unittest.skipIf(importlib.util.find_spec("PIL") is None, "Pillow is not installed")
class TestKilledWhileCompositing(MaskStageCase):
    def test_the_retry_does_not_reuse_a_half_written_composite(self):
        from PIL import Image

        for relative in ("cam1/a", "cam2/b"):
            Image.effect_noise((64, 64), 60).convert("RGB").save(self.capture / f"images/{relative}.jpg")
            mask = self.capture / f"masks/{relative}.png"
            mask.parent.mkdir(parents=True)
            Image.new("L", (64, 64), 255).save(mask)
        cfg = self.config(dataset="use_masks = true\nmask_extensions = png")
        script = PIPELINE_DIR / "scripts" / "rgb-mask" / "rgb-mask-batch.py"
        killed = subprocess.run(
            [sys.executable, "-c", KILLED_COMPOSITOR, str(script), "--images", str(cfg.images_path),
             "--masks", str(cfg.masks_path), "--output", str(cfg.masked_images_path)],
            capture_output=True)
        self.assertEqual(killed.returncode, 137, killed.stderr)

        with redirect_stdout(io.StringIO()):
            run_pipeline.composite_masked_images(cfg)

        for relative in ("cam1/a.png", "cam2/b.png"):
            with Image.open(cfg.masked_images_path / relative) as composite:
                composite.load()
        left = sorted(p.relative_to(cfg.masked_images_path).as_posix()
                      for p in cfg.masked_images_path.rglob("*") if p.is_file())
        self.assertEqual(left, ["cam1/a.png", "cam2/b.png"])

    def test_a_leftover_from_a_photograph_since_removed_never_reaches_sfm(self):
        self.write(self.capture / "masks/cam1/a.png")
        self.write(self.capture / "masks/cam2/b.png")
        cfg = self.config(dataset="use_masks = true\nmask_extensions = png")
        for name in ("cam1/a.png", "cam2/b.png", "cam2/.gone.png.part"):
            self.write(cfg.masked_images_path / name)
        self.assertIn("reused", run_pipeline.composite_masked_images(cfg)[0])
        self.assertFalse((cfg.masked_images_path / "cam2/.gone.png.part").exists())

    def test_a_camera_folder_named_like_a_temporary_file_is_left_alone(self):
        from PIL import Image

        (self.capture / "images/cam1/a.jpg").unlink()
        (self.capture / "images/cam2/b.jpg").unlink()
        for relative in ("cam", "cam.png.part/a"):
            photograph = self.capture / f"images/{relative}.jpg"
            mask = self.capture / f"masks/{relative}.png"
            for path, mode in ((photograph, "RGB"), (mask, "L")):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new(mode, (8, 8)).save(path)
        cfg = self.config(dataset="use_masks = true\nmask_extensions = png")

        def composite():
            with redirect_stdout(io.StringIO()):
                return run_pipeline.composite_masked_images(cfg)

        composite()
        self.assertIn("reused", composite()[0])
        (cfg.masked_images_path / "cam.png").unlink()  # redo the root photograph
        composite()
        self.assertTrue((cfg.masked_images_path / "cam.png").is_file())
        self.assertTrue((cfg.masked_images_path / "cam.png.part/a.png").is_file())


class TestSameStemPhotographs(MaskStageCase):
    """``a.jpg`` and ``a.jpeg`` would share one mask and one composite."""

    NAMED = r"cam1/a\.jpeg and cam1/a\.jpg"

    def setUp(self):
        super().setUp()
        self.write(self.capture / "images/cam1/a.jpeg")

    def test_refused_before_samask_runs(self):
        with self.assertRaisesRegex(StageError, self.NAMED):
            self.generate(self.config())
        self.assertEqual(self.calls(), [])

    def test_refused_before_supplied_masks_are_composited(self):
        self.write(self.capture / "masks/cam1/a.png")
        self.write(self.capture / "masks/cam2/b.png")
        cfg = self.config(dataset="use_masks = true\nmask_extensions = png")
        with mock.patch.object(run_pipeline, "run_command") as run, \
                self.assertRaisesRegex(StageError, self.NAMED):
            run_pipeline.composite_masked_images(cfg)
        run.assert_not_called()


class TestNearbyThresholds(MaskStageCase):
    def test_each_keeps_its_own_value_command_and_directory(self):
        found = []
        for text in ("0.5000001", "0.5000002"):
            cfg = self.config("object = plant\nsamask_dir = {samask}\nscore_thresh = " + text)
            command = run_pipeline.samask_command(cfg, run_pipeline._photographs(cfg))
            self.assertEqual(command[command.index("--score-thresh") + 1], text)
            self.assertIn(f"-t{text}-", str(cfg.masks_path))
            self.assertIn(f"score_thresh = {text},", cfg.notes[0])
            found.append((cfg.masks_path, cfg.masked_images_path))
        self.assertEqual(len(set(found)), 2)


if __name__ == "__main__":
    unittest.main()
