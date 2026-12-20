"""Deterministic example scene for the IMM exporter (Phase B).

Builds a small scene exercising every export path — grease-pencil paint,
picture, sound, spawn area (camera), and a parent/child hierarchy — and
ships a CLI self-test that exports a ``.imm`` file, validates it with the
Phase A reader and prints a JSON summary.

Run headless (Blender 5.2+):

    blender -b --factory-startup --python-exit-code 1 \
        --python examples/make_test_scene.py -- --imm /tmp/out.imm

Optional flags (after ``--``): ``--workdir DIR`` (asset temp dir),
``--blend PATH`` (save the .blend), ``--imm PATH`` (export + validate).
Prints ``TEST_OK`` and exits 0 on success, ``TEST_FAIL`` and exit 1 on
failure.
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import tempfile
import zlib

import bpy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# pure-Python asset writers (no Blender image APIs needed)

def write_test_png(path: str, width: int = 64, height: int = 64) -> None:
    """64x64 RGBA gradient PNG with alpha 200 (exercises the PNG/RGBA path)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        for x in range(width):
            raw += bytes(((x * 4) % 256, (y * 4) % 256, 128, 200))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # RGBA
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def write_test_wav(path: str, seconds: float = 0.5, freq: float = 440.0,
                   rate: int = 44100) -> None:
    """0.5 s 440 Hz mono 16-bit PCM sine (via the stdlib wave module)."""
    import wave
    n = int(seconds * rate)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            v = int(20000.0 * math.sin(2.0 * math.pi * freq * (i / rate)))
            frames += struct.pack("<h", v)
        w.writeframes(bytes(frames))


# ---------------------------------------------------------------------------
# scene builder

def build_test_scene(scene=None, workdir=None) -> dict:
    """Build the deterministic test scene.  Assumes a fresh/empty scene.

    Returns a dict with paths (workdir, image, wav) and object references.
    """
    if scene is None:
        scene = bpy.context.scene
    if workdir is None:
        workdir = tempfile.mkdtemp(prefix="imm_blender_test_")
    os.makedirs(workdir, exist_ok=True)

    # timeline
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 24
    scene.render.fps_base = 1.0
    scene["imm_background"] = (0.05, 0.06, 0.08)

    # assets
    image_path = os.path.join(workdir, "test_image.png")
    write_test_png(image_path)
    wav_path = os.path.join(workdir, "test_beep.wav")
    write_test_wav(wav_path)

    img = bpy.data.images.load(image_path)
    img.name = "TestImage"
    img.use_fake_user = True
    snd = bpy.data.sounds.load(wav_path)
    snd.name = "TestBeep"

    collection = scene.collection
    objects = {}

    # --- grease pencil "Strokes" (animated) ---------------------------------
    gp = bpy.data.grease_pencils.new("StrokesGP")
    gp_obj = bpy.data.objects.new("Strokes", gp)
    collection.objects.link(gp_obj)
    gp_obj.location = (0.0, 0.0, 1.5)
    gp_obj.rotation_euler = (0.0, 0.0, 0.3)
    gp_obj.scale = (1.0, 1.0, 1.0)

    layer = gp.layers.new("Ink")
    layer.opacity = 1.0

    # frame 1: two strokes
    frame1 = layer.frames.new(1)
    drawing1 = frame1.drawing
    drawing1.add_strokes([5, 3])
    stroke_a = drawing1.strokes[0]
    stroke_a.cyclic = False
    for j in range(5):
        p = stroke_a.points[j]
        _set_point(p, (0.25 * j, 0.0, 0.0), 0.02 + 0.0075 * j,
                   (0.9, 0.2, 0.1, 1.0), 1.0)
    stroke_b = drawing1.strokes[1]
    stroke_b.cyclic = False
    for j in range(3):
        p = stroke_b.points[j]
        _set_point(p, (0.1 * j, 0.5 + 0.05 * j, 0.1), 0.03,
                   (0.1, 0.4, 0.9, 0.8), 0.5)

    # frame 13: one stroke (different positions -> two drawings -> animation)
    frame13 = layer.frames.new(13)
    drawing2 = frame13.drawing
    drawing2.add_strokes([4])
    stroke_c = drawing2.strokes[0]
    stroke_c.cyclic = False
    for j in range(4):
        p = stroke_c.points[j]
        _set_point(p, (0.2 * j, 0.1 * j, -0.2), 0.03,
                   (0.2, 0.8, 0.3, 1.0), 0.9)

    # animate the object so Transform baking produces keys
    gp_obj.location = (0.0, 0.0, 1.5)
    gp_obj.keyframe_insert("location", frame=1)
    gp_obj.location = (1.0, 0.0, 1.5)
    gp_obj.keyframe_insert("location", frame=24)
    gp_obj.location = (0.0, 0.0, 1.5)
    objects["strokes"] = gp_obj

    # --- empty picture "Photo" (animated) ------------------------------------
    photo = bpy.data.objects.new("Photo", None)
    collection.objects.link(photo)
    photo.location = (2.0, 0.0, 1.2)
    photo.rotation_euler = (1.5708, 0.0, 0.0)
    photo["imm_image"] = "TestImage"
    photo["imm_picture_type"] = "Image2D"
    photo.location = (2.0, 0.0, 1.2)
    photo.keyframe_insert("location", frame=1)
    photo.location = (2.5, 0.0, 1.2)
    photo.keyframe_insert("location", frame=24)
    photo.location = (2.0, 0.0, 1.2)
    objects["photo"] = photo

    # --- speaker "Beep" -------------------------------------------------------
    speaker = bpy.data.speakers.new("BeepSpeaker")
    beep = bpy.data.objects.new("Beep", speaker)
    collection.objects.link(beep)
    beep.location = (-2.0, 0.0, 1.0)
    speaker.sound = snd
    speaker.distance_max = 12.0
    speaker.volume = 0.8
    beep["imm_atten_type"] = "Logarithmic"
    objects["beep"] = beep

    # --- camera "Cam" (spawn area, initial) -----------------------------------
    cam_data = bpy.data.cameras.new("CamData")
    cam = bpy.data.objects.new("Cam", cam_data)
    collection.objects.link(cam)
    cam.location = (0.0, -3.0, 1.6)
    cam.rotation_euler = (1.4, 0.0, 0.0)
    cam["imm_spawn_radius"] = 1.5
    cam["imm_spawn_tracking"] = "EYE"
    cam["imm_spawn_translate_x"] = True
    cam["imm_spawn_translate_y"] = True
    cam["imm_spawn_translate_z"] = True
    scene.camera = cam
    objects["cam"] = cam

    # --- hierarchy: "Props" empty group with child ----------------------------
    props = bpy.data.objects.new("Props", None)
    collection.objects.link(props)
    props.location = (1.0, 1.0, 0.0)
    child = bpy.data.objects.new("ChildEmpty", None)
    collection.objects.link(child)
    child.parent = props
    child.location = (0.0, 0.0, 1.0)
    objects["props"] = props
    objects["child"] = child

    # make sure the view layer sees everything
    bpy.context.view_layer.update()
    try:
        bpy.context.view_layer.objects.active = gp_obj
    except Exception:
        pass

    return {"workdir": workdir, "image": image_path, "wav": wav_path,
            "objects": objects, "scene": scene}


def _set_point(p, pos, radius, rgba, opacity):
    """Assign GPv3 point attributes (tuple assignment with component fallback)."""
    try:
        p.position = pos
    except (TypeError, ValueError):
        p.position.x, p.position.y, p.position.z = pos[0], pos[1], pos[2]
    p.radius = float(radius)
    p.opacity = float(opacity)
    try:
        p.vertex_color = rgba
    except (TypeError, ValueError):
        p.vertex_color = (rgba[0], rgba[1], rgba[2], rgba[3])


# ---------------------------------------------------------------------------
# exporter loader (flat dev import, with extension fallbacks)

def load_exporter():
    try:
        import blender_export  # flat: repo root on sys.path
        return blender_export
    except ImportError:
        pass
    for pkg in ("imm_export_blender", "bl_ext.user_default.imm_export_blender"):
        try:
            module = __import__(pkg, fromlist=["blender_export"])
            return module.blender_export
        except ImportError:
            continue
    raise ImportError("cannot import blender_export (add the repository root "
                      "to sys.path or install the extension)")


def load_imm():
    try:
        import imm
        return imm
    except ImportError:
        pass
    for pkg in ("imm_export_blender", "bl_ext.user_default.imm_export_blender"):
        try:
            module = __import__(pkg + ".imm", fromlist=["imm"])
            return module.imm
        except ImportError:
            continue
    raise ImportError("cannot import the imm package")


# ---------------------------------------------------------------------------
# CLI

def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--blend", default=None)
    parser.add_argument("--imm", default=None)
    known, _unknown = parser.parse_known_args(args)

    print("Blender", bpy.app.version_string)

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)

    # fresh empty scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    info = build_test_scene(bpy.context.scene, known.workdir)
    print("built test scene in", info["workdir"])

    if known.blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(known.blend))
        print("saved", os.path.abspath(known.blend))

    if not known.imm:
        print("TEST_OK (scene built; no --imm path given, export skipped)")
        return 0

    exporter = load_exporter()
    imm_mod = load_imm()
    imm_path = os.path.abspath(known.imm)
    stats = exporter.export_scene(bpy.context, imm_path, bake_animation=True,
                                  audio_codec="AUTO")
    with open(imm_path, "rb") as f:
        data = f.read()
    problems = imm_mod.validate_bytes(data)
    seq = imm_mod.read_bytes(data)
    summary = {
        "file": imm_path,
        "bytes": len(data),
        "blender": bpy.app.version_string,
        "validation": problems,
        "export_stats": stats,
        "sequence": {
            "type": int(seq.type),
            "frame_rate": seq.frame_rate,
            "layers": len(seq.all_layers()),
            "initial_spawn_area": (seq.full_name(seq.initial_spawn_area)
                                   if seq.initial_spawn_area is not None else None),
        },
    }
    print("summary:", summary)
    if problems:
        print("TEST_FAIL (validation reported problems)")
        return 1
    if not os.path.isfile(imm_path) or len(data) == 0:
        print("TEST_FAIL (empty output)")
        return 1
    print("TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
