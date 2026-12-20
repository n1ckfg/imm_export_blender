"""Blender-side integration tests for the IMM exporter (Phase B).

Runs inside Blender (5.2+):

    blender -b --factory-startup --python-exit-code 1 \
        --python tests/test_blender_export.py

With plain CPython (no bpy) the whole module is skipped:

    python3 -m unittest tests.test_blender_export
"""

from __future__ import annotations

import os
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
_EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

try:
    import bpy  # noqa: F401
    HAVE_BPY = True
except ImportError:
    HAVE_BPY = False


@unittest.skipUnless(HAVE_BPY, "requires bpy (run inside Blender)")
class TestBlenderExport(unittest.TestCase):
    exporter = None
    imm = None
    scene_info = None

    @classmethod
    def setUpClass(cls):
        import make_test_scene
        cls.imm = __import__("imm")
        cls.exporter = make_test_scene.load_exporter()

    @classmethod
    def tearDownClass(cls):
        import bpy
        # restore an empty scene so other tooling is not surprised
        try:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        except Exception:
            pass

    # -- helpers -------------------------------------------------------------

    def _build_default_scene(self):
        import bpy
        import make_test_scene
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene_info = make_test_scene.build_test_scene(bpy.context.scene)
        return self.scene_info

    def _find(self, seq, name, type_=None):
        for la in seq.all_layers():
            if la.name == name and (type_ is None or la.type == type_):
                return la
        return None

    def _export(self, filepath, **kwargs):
        return self.exporter.export_scene(bpy.context, filepath, **kwargs)

    # -- tests ---------------------------------------------------------------

    def _op_registered(self):
        try:
            bpy.ops.export_scene.imm.get_rna_type()
            return True
        except Exception:
            return False

    def test_exporter_function_available(self):
        import bpy
        self._build_default_scene()
        self.assertTrue(callable(self.exporter.export_scene))
        self.assertTrue(callable(self.exporter.build_sequence))
        self.assertTrue(callable(self.exporter.ExportError))
        has_op = self._op_registered()
        if not has_op:
            try:
                bpy.ops.preferences.addon_enable(
                    module='bl_ext.user_default.imm_export_blender')
            except Exception:
                pass
            has_op = self._op_registered()
        if has_op:
            # operator is registered (installed extension path)
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "op.imm")
                result = bpy.ops.export_scene.imm(filepath=out)
                self.assertEqual({'FINISHED'}, result)
                self.assertTrue(os.path.isfile(out)
                                and os.path.getsize(out) > 0)
        else:
            print("[imm] operator not registered; operator path skipped "
                  "(standalone --python run)")

    def test_export_and_validate(self):
        import bpy
        from imm.document import (AnimProperty, LayerType, SequenceType)

        self._build_default_scene()

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "test.imm")
            stats = self._export(out, bake_animation=True, audio_codec="AUTO")
            self.assertTrue(os.path.isfile(out))
            self.assertGreater(os.path.getsize(out), 0)
            self.assertEqual(24, stats["frames"])
            self.assertEqual(24, stats["fps"])

            with open(out, "rb") as f:
                data = f.read()
            self.assertEqual([], self.imm.validate_bytes(data))

            seq = self.imm.read_bytes(data)

            # tree
            root = seq.root
            self.assertEqual("Root", root.name)
            self.assertEqual(LayerType.GROUP, root.type)
            strokes = self._find(seq, "Strokes", LayerType.GROUP)
            self.assertIsNotNone(strokes, "GP group layer 'Strokes' missing")
            ink = self._find(seq, "Ink", LayerType.PAINT)
            self.assertIsNotNone(ink, "paint layer 'Ink' missing")
            self.assertIn(ink, strokes.children)
            self.assertIsNotNone(self._find(seq, "Photo", LayerType.PICTURE))
            self.assertIsNotNone(self._find(seq, "Beep", LayerType.SOUND))
            cam = self._find(seq, "Cam", LayerType.SPAWNAREA)
            self.assertIsNotNone(cam, "spawn area layer 'Cam' missing")
            self.assertIsNotNone(seq.initial_spawn_area)
            self.assertTrue(seq.full_name(seq.initial_spawn_area).endswith("Cam"))

            # category: animated + has sound
            self.assertEqual(SequenceType.ANIMATED, seq.type)
            caps = self.imm.inspect_bytes(data)["category"]["caps"]
            self.assertTrue(caps & 2, "caps bit 1 (hasSound) not set")

            # paint content decoded
            self.assertGreater(ink.impl.get_num_drawings(), 1)
            self.assertEqual(24, len(ink.impl.frame_to_drawing))
            self.assertNotEqual(ink.impl.frame_to_drawing[0],
                                ink.impl.frame_to_drawing[12])
            total_points = 0
            for drawing in ink.impl.drawings:
                for ele in drawing.elements:
                    self.assertGreater(len(ele.points), 0)
                    total_points += len(ele.points)
            self.assertGreater(total_points, 0)
            (mn, mx) = ink.impl.drawings[0].compute_bounding_box()
            self.assertIsNotNone(mn)
            # stroke A runs along +X in the GP object's local space
            self.assertLess(mn[0], 0.1)
            self.assertGreater(mx[0], 0.5)
            self.assertLess(abs(mn[1]), 0.35)
            self.assertLess(abs(mn[2]), 0.35)

            # picture asset bytes equal the source PNG
            png_path = self.scene_info["image"]
            with open(png_path, "rb") as f:
                png_bytes = f.read()
            photo = self._find(seq, "Photo", LayerType.PICTURE)
            self.assertEqual(png_bytes, photo.impl.image_bytes)
            self.assertEqual(1, int(photo.impl.asset_format))  # PNG

            # sound asset encoded (AUTO -> opus/ogg on the pod, wav fallback)
            beep = self._find(seq, "Beep", LayerType.SOUND)
            self.assertIn(int(beep.impl.asset_format), (3, 4, 5))
            self.assertGreater(len(beep.impl.audio_bytes), 0)

            # baked transforms
            self.assertGreater(
                strokes.get_num_anim_keys(AnimProperty.TRANSFORM), 1)
            props = self._find(seq, "Props", LayerType.GROUP)
            self.assertIsNotNone(props)
            self.assertEqual(
                0, props.get_num_anim_keys(AnimProperty.TRANSFORM))
            child = self._find(seq, "ChildEmpty", LayerType.GROUP)
            self.assertIsNotNone(child, "child empty layer missing")
            self.assertIn(child, props.children)

            self.assertEqual("Root/Cam", stats["spawn_area"])

    def test_defaults_without_camera(self):
        import bpy
        from imm.document import LayerType

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = 10
        scene.render.fps = 24
        scene.render.fps_base = 1.0
        gp = bpy.data.grease_pencils.new("Ink")
        obj = bpy.data.objects.new("Strokes", gp)
        scene.collection.objects.link(obj)
        layer = gp.layers.new("L")
        frame = layer.frames.new(1)
        frame.drawing.add_strokes([2])
        pts = frame.drawing.strokes[0].points
        pts[0].position = (0.0, 0.0, 0.0)
        pts[1].position = (1.0, 0.0, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "nocam.imm")
            self.exporter.export_scene(bpy.context, out)
            seq = self.imm.read_file(out)
            spawn = self._find(seq, "NewSpawnArea0", LayerType.SPAWNAREA)
            self.assertIsNotNone(spawn, "default spawn area missing")
            self.assertIn(spawn, seq.root.children)
            self.assertEqual("Root/NewSpawnArea0", seq.full_name(seq.initial_spawn_area))

    def test_bad_framerate(self):
        import bpy
        from imm.document import LayerType

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = 10
        scene.render.fps = 23
        scene.render.fps_base = 1.0
        gp = bpy.data.grease_pencils.new("Ink")
        obj = bpy.data.objects.new("Strokes", gp)
        scene.collection.objects.link(obj)

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "bad.imm")
            with self.assertRaises(self.exporter.ExportError):
                self.exporter.export_scene(bpy.context, out)

    def test_manifest(self):
        path = os.path.join(REPO_ROOT, "blender_manifest.toml")
        self.assertTrue(os.path.isfile(path))
        with open(path, "rb") as f:
            manifest = tomllib.load(f)
        for key in ("schema_version", "id", "version", "name", "tagline",
                    "maintainer", "type", "blender_version_min", "license"):
            self.assertIn(key, manifest)
        self.assertEqual("imm_export_blender", manifest["id"])
        self.assertEqual("add-on", manifest["type"])


if __name__ == "__main__":
    sys.argv = [sys.argv[0]]
    unittest.main(argv=[sys.argv[0]], verbosity=2)
