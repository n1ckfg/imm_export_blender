"""Blender scene -> ``imm.document.Sequence`` mapping (Phase B).

Maps a live Blender 5.2 scene onto the pure-Python ``imm`` core:

* Blender is Z-up, IMM is Y-up.  The conversion constant

  ``C = [[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]``

  (standard column-vector math matrix, ``C @ (x,y,z,1) = (x, z, -y, 1)``)
  is applied at the *layer transform* level:
  ``layer.transform = trans3d.from_matrix(C @ M_local)`` where ``M_local``
  is the object matrix in the space of its nearest exported ancestor
  (``M_local = ancestor.matrix_world.inverted() @ obj.matrix_world``).
  All content data (grease-pencil stroke points, spawn volume numbers)
  stays in raw Blender object-local coordinates.
* 1 Blender unit == 1 meter, ticks come from ``imm.tick`` (12600/s).

Only this module (plus ``__init__.py``) imports Blender modules at import
time.  Works both inside the installed extension package
(``from .imm import ...``) and with the repository root on ``sys.path``
(flat ``from imm import ...`` fallback).
"""

from __future__ import annotations

import bisect
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

try:  # installed as a Blender extension: package-relative import
    from .imm import (AnimProperty, AssetFormat, AttenuationType,
                      BrushSectionType, Drawing, Element, Interpolation,
                      LayerPaint, LayerPicture, LayerSound, LayerSpawnArea,
                      LayerType, ModifierType, PictureType, Point, Quat,
                      Sequence, SequenceType, SoundModifier, SpatialType,
                      SpawnTracking, Trans3d, VisibilityType, export_to_file,
                      tick)
except ImportError:  # dev: repository root on sys.path
    from imm import (AnimProperty, AssetFormat, AttenuationType,
                     BrushSectionType, Drawing, Element, Interpolation,
                     LayerPaint, LayerPicture, LayerSound, LayerSpawnArea,
                     LayerType, ModifierType, PictureType, Point, Quat,
                     Sequence, SequenceType, SoundModifier, SpatialType,
                     SpawnTracking, Trans3d, VisibilityType, export_to_file,
                     tick)

import bpy


class ExportError(Exception):
    """Raised for unsupported/invalid input scenes or assets."""


# ---------------------------------------------------------------------------
# constants

# Blender (Z-up) -> IMM (Y-up) conversion, standard column-vector matrix.
_COORD_MATRIX = np.array(
    [[1.0, 0.0, 0.0, 0.0],
     [0.0, 0.0, 1.0, 0.0],
     [0.0, -1.0, 0.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

# (approximate) triangles per brush section type per stroke segment
_TRI_LUT = {0: 1, 1: 1, 2: 7, 3: 7, 4: 4}

_KIND_LAYER_TYPE = {
    "PICTURE": LayerType.PICTURE,
    "SOUND": LayerType.SOUND,
    "SPAWNAREA": LayerType.SPAWNAREA,
}
_KIND_LABEL = {"PICTURE": "Picture", "SOUND": "Sound", "SPAWNAREA": "SpawnArea"}

_PICTURE_TYPE_STRINGS = {
    "image2d": 0, "image_2d": 0,
    "equirectmono": 1, "equirect_mono": 1, "360_equirect": 1,
    "360_equirect_mono": 1, "image_360_equirect_mono": 1,
    "equirectstereo": 2, "equirect_stereo": 2,
    "360_equirect_stereo": 2, "image_360_equirect_stereo": 2,
    "cubemapcross": 3, "cubemap_cross": 3, "cubemap_cross_mono": 3,
    "image_360_cubemap_cross_mono": 3,
    "cubemapvstrip": 4, "cubemap_vstrip": 4, "cubemap_vstrip_mono": 4,
    "image_360_cubemap_vstrip_mono": 4,
}

_SPATIAL_STRINGS = {"flat": 0, "ambisonic": 1, "positional": 2}
_ATTENUATION_STRINGS = {"none": 0, "linear": 1, "logarithmic": 2}
_MODIFIER_STRINGS = {"none": 0, "cone": 1, "frus": 2}
_SPAWN_VOLUME_STRINGS = {"sphere": 0, "box": 1}
_TRACKING_STRINGS = {"eye": 1, "floor": 0}

_LAYER_COUNT_LABELS = {
    LayerType.GROUP: "Group",
    LayerType.PAINT: "Paint",
    LayerType.PICTURE: "Picture",
    LayerType.SOUND: "Sound",
    LayerType.SPAWNAREA: "SpawnArea",
}


# ---------------------------------------------------------------------------
# small helpers

def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


def _len3(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _normalize3(v):
    n = _len3(v)
    if n < 1e-12:
        return None
    return (v[0] / n, v[1] / n, v[2] / n)


def _image_magic_format(data: bytes):
    """AssetFormat.PNG/JPG by magic bytes, else None."""
    if data[:8] == _PNG_MAGIC:
        return AssetFormat.PNG
    if data[:3] == _JPEG_MAGIC:
        return AssetFormat.JPG
    return None


def _audio_magic_ext(data: bytes):
    """File extension guess from audio container magic (for ffmpeg input)."""
    if data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WAVE":
        return ".wav"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and
                              (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    return None


def _parse_enum(container, key, str_map, valid_ints, default, owner, warnings):
    """Read an enum-like custom property (int, float or string)."""
    val = container.get(key, None)
    if val is None:
        return default
    if isinstance(val, bool):
        warnings.append(f"{owner}: invalid {key} value {val!r}, using default")
        return default
    if isinstance(val, (int, float)):
        iv = int(val)
        if iv in valid_ints:
            return iv
        warnings.append(f"{owner}: {key}={val!r} out of range, using default")
        return default
    if isinstance(val, str):
        s = val.strip().lower().replace("-", "_")
        if s in str_map:
            return str_map[s]
        warnings.append(f"{owner}: unknown {key} value {val!r}, using default")
        return default
    warnings.append(f"{owner}: invalid {key} type {type(val).__name__}, using default")
    return default


def _parse_bool(container, key, default):
    val = container.get(key, None)
    if val is None:
        return default
    try:
        return bool(val)
    except Exception:
        return default


def _parse_float(container, key, default, clamp_min=None, clamp_max=None):
    val = container.get(key, None)
    if val is None:
        v = float(default)
    else:
        try:
            v = float(val)
        except (TypeError, ValueError):
            v = float(default)
    if not math.isfinite(v):
        v = float(default)
    if clamp_min is not None:
        v = max(clamp_min, v)
    if clamp_max is not None:
        v = min(clamp_max, v)
    return v


def _parse_vec3(container, key, default, owner, warnings):
    val = container.get(key, None)
    if val is None:
        return tuple(float(c) for c in default)
    try:
        vals = tuple(float(c) for c in val)
    except (TypeError, ValueError):
        warnings.append(f"{owner}: invalid {key} (expected 3 floats), using default")
        return tuple(float(c) for c in default)
    if len(vals) != 3 or not all(math.isfinite(c) for c in vals):
        warnings.append(f"{owner}: invalid {key} (expected 3 floats), using default")
        return tuple(float(c) for c in default)
    return vals


def _trans_from_blender(m_local) -> Trans3d:
    """4x4 mathutils matrix (Blender object-local space) -> IMM Trans3d."""
    m = np.array([[float(c) for c in row] for row in m_local], dtype=np.float64)
    return Trans3d.from_matrix(_COORD_MATRIX @ m)


def _trans_close(a: Trans3d, b: Trans3d, tol: float = 1e-9) -> bool:
    """Sign-invariant transform equality test (quat dot ~ +-1)."""
    if a.flip != b.flip:
        return False
    if abs(a.scale - b.scale) > tol:
        return False
    for i in range(3):
        if abs(a.translation[i] - b.translation[i]) > tol:
            return False
    qa, qb = a.rotation, b.rotation
    dot = qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w
    return abs(dot) >= 1.0 - tol


def _quat_negated(q: Quat) -> Quat:
    return Quat(-q.x, -q.y, -q.z, -q.w)


# ---------------------------------------------------------------------------
# audio encoding

_AUDIO_CACHE = {}


def _ffprobe_channels(source_path: str):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=channels", "-of", "csv=p=0", source_path],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.decode("ascii", "ignore").strip().splitlines()
    if out and out[0].strip().isdigit():
        return max(1, int(out[0].strip()))
    return None


def _ffmpeg_encode(source_path: str, codec_args, opus_bitrate: int):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    if codec_args[0] == "-c:a" and codec_args[1] == "libopus":
        bitrate = max(8000, int(opus_bitrate))
        extra = ["-c:a", "libopus", "-b:a", "{}k".format(bitrate // 1000)]
    else:
        extra = list(codec_args)
    cmd = ([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", source_path,
            "-vn", "-map", "0:a:0"] + extra + ["-f", "ogg", "pipe:1"])
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=120)
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return proc.stdout


def _encode_codec(source_path: str, codec: str, opus_bitrate: int):
    """Encode one codec; returns (AssetFormat, num_channels, bytes) or None."""
    key = (os.path.abspath(source_path), codec)
    if key in _AUDIO_CACHE:
        return _AUDIO_CACHE[key]
    result = None
    if codec == "OPUS":
        out = _ffmpeg_encode(source_path, ["-c:a", "libopus"], opus_bitrate)
        if out is not None:
            channels = _ffprobe_channels(source_path)
            if channels is None:
                channels = 2
            result = (AssetFormat.OPUS, channels, out)
    elif codec == "OGG":
        out = _ffmpeg_encode(source_path, ["-c:a", "libvorbis", "-q:a", "5"],
                             opus_bitrate)
        if out is not None:
            result = (AssetFormat.OGG, None, out)
    elif codec == "WAV":
        try:
            with open(source_path, "rb") as fh:
                data = fh.read()
        except OSError:
            data = b""
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            result = (AssetFormat.WAV, None, data)
    _AUDIO_CACHE[key] = result
    return result


def encode_audio(source_path: str, codec: str, opus_bitrate: int = 96000):
    """Encode ``source_path`` for the requested codec.

    ``codec``: 'AUTO' (OPUS -> OGG -> WAV fallback), 'OPUS', 'OGG' or 'WAV'.
    Returns (AssetFormat, num_channels_or_None, encoded_bytes); raises
    ExportError when nothing works.
    """
    codec = (codec or "AUTO").upper()
    if codec == "AUTO":
        for c in ("OPUS", "OGG", "WAV"):
            result = _encode_codec(source_path, c, opus_bitrate)
            if result is not None:
                return result
        raise ExportError(
            "could not encode audio file {!r}: ffmpeg is missing or failed "
            "and the source is not RIFF/WAV".format(source_path))
    if codec not in ("OPUS", "OGG", "WAV"):
        raise ExportError(f"unsupported audio codec {codec!r}")
    result = _encode_codec(source_path, codec, opus_bitrate)
    if result is not None:
        return result
    raise ExportError(
        f"audio encoding failed for {source_path!r} with codec {codec} "
        "(ffmpeg missing/failed, or source is not WAV for codec WAV)")


# ---------------------------------------------------------------------------
# object classification

def _collect_candidates(context, selected_only: bool):
    """Export candidates in deterministic view-layer order."""
    scene_objs = context.view_layer.objects
    if selected_only:
        selected = set(context.selected_objects)
    candidates = []
    for o in scene_objs:
        if selected_only and o not in selected:
            continue
        try:
            if not o.visible_get():
                continue
        except Exception:
            pass
        if o.hide_render:
            continue
        candidates.append(o)
    return candidates


def _classify(obj) -> tuple:
    """Returns (kind, warning). kind in GROUP/PAINT/PICTURE/SOUND/SPAWNAREA or None."""
    t = obj.type
    if t == 'EMPTY':
        img_name = obj.get("imm_image", None)
        if isinstance(img_name, str) and img_name:
            return ("PICTURE", None)
        return ("GROUP", None)
    if t == 'MESH':
        if obj.get("imm_picture", False):
            return ("PICTURE", None)
        return (None, f"skipped MESH object {obj.name!r} without the "
                      "'imm_picture' custom property (meshes are not exported)")
    if t == 'GREASEPENCIL':
        return ("PAINT", None)
    if t == 'SPEAKER':
        snd = obj.data.sound if obj.data is not None else None
        if snd is None:
            return (None, f"skipped SPEAKER object {obj.name!r} without a sound datablock")
        return ("SOUND", None)
    if t == 'CAMERA':
        return ("SPAWNAREA", None)
    return (None, f"skipped unsupported object type {t} ({obj.name!r})")


def _nearest_exported_ancestor(obj, exported_set):
    p = obj.parent
    while p is not None:
        if p in exported_set:
            return p
        p = p.parent
    return None


# ---------------------------------------------------------------------------
# grease pencil

def _gp_layer_name(gp_layer) -> str:
    """Grease-pencil layer display name (GPv3 uses 'info', legacy 'name')."""
    info = getattr(gp_layer, "info", None)
    if isinstance(info, str) and info:
        return info
    name = getattr(gp_layer, "name", None)
    if isinstance(name, str) and name:
        return name
    return "GP Layer"


def _build_paint_impl(gp_layer, obj, fps: int, frame_start: int, num_frames: int,
                      cam_local, warnings):
    """Build the LayerPaint impl for one grease-pencil layer.

    Scene frame f maps to the GP frame with the greatest
    ``frame_number <= f``; each distinct GP frame becomes one Drawing (in
    order of first use).  Content points stay in the GP object's local
    coordinates.
    """
    lp = LayerPaint(version=1, fps_num=fps, fps_den=1, max_repeat_count=1)
    frames = list(gp_layer.frames)
    numbers = [int(fr.frame_number) for fr in frames]
    drawing_idx_by_number = {}
    drawings = []
    frame_to_drawing = []
    empty_idx = None
    for i in range(num_frames):
        fn = frame_start + i
        j = bisect.bisect_right(numbers, fn) - 1
        if j < 0:
            if empty_idx is None:
                empty_idx = len(drawings)
                drawings.append(Drawing())
            frame_to_drawing.append(empty_idx)
            continue
        gp_number = numbers[j]
        di = drawing_idx_by_number.get(gp_number)
        if di is None:
            di = len(drawings)
            drawing_idx_by_number[gp_number] = di
            drawings.append(_convert_gp_drawing(frames[j].drawing, cam_local,
                                                obj.name, warnings))
        frame_to_drawing.append(di)
    if not drawings:
        # GP layer with no frames at all: one shared empty drawing
        drawings.append(Drawing())
        frame_to_drawing = [0] * num_frames
    lp.drawings = drawings
    lp.frame_to_drawing = frame_to_drawing
    return lp


def _stroke_tangent(positions, i):
    """Port of ``Element::ComputeTangent`` (forward/backward differences)."""
    n = len(positions)
    fwd = None
    for j in range(i + 1, n):
        d = _sub3(positions[j], positions[i])
        if _len3(d) >= 1e-7:
            fwd = d
            break
    bwd = None
    for j in range(i - 1, -1, -1):
        d = _sub3(positions[i], positions[j])  # backward difference: cur - prev
        if _len3(d) >= 1e-7:
            bwd = d
            break
    if fwd is not None or bwd is not None:
        nv = _normalize3(_add3(fwd if fwd is not None else (0.0, 0.0, 0.0),
                               bwd if bwd is not None else (0.0, 0.0, 0.0)))
        if nv is not None:
            return nv
    v = _add3(_sub3(positions[-1], positions[0]), (1e-6, 2e-6, 3e-6))
    nv = _normalize3(v)
    return nv if nv is not None else (0.0, 0.0, 1.0)


def _convert_gp_drawing(drawing, cam_local, owner, warnings) -> Drawing:
    """GP drawing -> imm Drawing (CIRCLE brush, always-visible elements)."""
    elements = []
    for stroke in drawing.strokes:
        try:
            cyclic = bool(stroke.cyclic)
        except Exception:
            cyclic = False
        pts = list(stroke.points)
        if cyclic and len(pts) >= 3:
            pts = pts + [pts[0]]  # close the loop
        if len(pts) < 2:
            continue
        data = []
        ok = True
        for p in pts:
            try:
                pos = (float(p.position[0]), float(p.position[1]), float(p.position[2]))
            except Exception:
                ok = False
                break
            if not all(math.isfinite(c) for c in pos):
                ok = False
                break
            try:
                wid = max(0.0, float(p.radius))
            except Exception:
                wid = 0.0
            try:
                vc = p.vertex_color
                r, g, b, a = float(vc[0]), float(vc[1]), float(vc[2]), float(vc[3])
            except Exception:
                r, g, b, a = 1.0, 1.0, 1.0, 1.0
            if not all(math.isfinite(c) for c in (r, g, b, a)):
                r, g, b, a = 1.0, 1.0, 1.0, 1.0
            try:
                op = float(p.opacity)
            except Exception:
                op = 1.0
            if not math.isfinite(op):
                op = 1.0
            data.append((pos, wid,
                         (_clamp01(r), _clamp01(g), _clamp01(b)),
                         _clamp01(a * op)))
        if not ok or len(data) < 2:
            continue
        positions = [d[0] for d in data]
        widths = [d[1] for d in data]
        if all(w <= 0.0 for w in widths) and all(pos == positions[0] for pos in positions):
            warnings.append(f"{owner}: skipped degenerate grease-pencil stroke "
                            "(identical points, zero width)")
            continue
        points = []
        for i, (pos, wid, col, tra) in enumerate(data):
            tan = _stroke_tangent(positions, i)
            if cam_local is not None:
                to_cam = _normalize3(_sub3(cam_local, pos)) or (0.0, 0.0, 1.0)
            else:
                to_cam = (0.0, 0.0, 1.0)
            nor = _cross3(tan, to_cam)
            if _len3(nor) < 1e-6:
                base = (0.0, 0.0, 1.0) if abs(tan[2]) < 0.9 else (0.0, 1.0, 0.0)
                nor = _normalize3(_cross3(tan, base)) or (0.0, 1.0, 0.0)
            else:
                nor = _normalize3(nor)
            points.append(Point(pos, nor, to_cam, col, tra, wid))
        elements.append(Element(points, brush=BrushSectionType.CIRCLE,
                                visible=VisibilityType.ALWAYS))
    return Drawing(elements)


# ---------------------------------------------------------------------------
# picture assets

def _resolve_picture_image(obj, warnings):
    """bpy.types.Image for a picture-mapped object, or ExportError."""
    name = obj.get("imm_image", None)
    if isinstance(name, str) and name:
        if name in bpy.data.images:
            return bpy.data.images[name]
        raise ExportError(f"{obj.name}: image datablock {name!r} ('imm_image') "
                          "not found in bpy.data.images")
    # MESH picture without imm_image: first image texture node on materials
    mesh = obj.data
    if mesh is not None:
        for mat in mesh.materials:
            if mat is None or not mat.use_nodes or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image is not None:
                    return node.image
    raise ExportError(f"{obj.name}: no image for picture layer (set the "
                      "'imm_image' custom property or use an image texture node)")


def _load_image_asset(img, owner, warnings):
    """(AssetFormat, bytes) for a bpy image: packed data, file bytes, or
    converted through img.save_render as a documented fallback."""
    data = None
    try:
        if img.packed_file is not None:
            data = bytes(img.packed_file.data)
    except Exception:
        data = None
    if data is None:
        path = bpy.path.abspath(img.filepath or "")
        if path and os.path.isfile(path):
            try:
                with open(path, "rb") as fh:
                    data = fh.read()
            except OSError as ex:
                raise ExportError(f"{owner}: cannot read image file {path!r}: {ex}")
    if data is not None:
        fmt = _image_magic_format(data)
        if fmt is not None:
            return (fmt, data)
    # conversion fallback: render through Blender to PNG (scene color
    # management applies; prefer PNG/JPEG sources)
    warnings.append(f"{owner}: image {img.name!r} is not PNG/JPEG; "
                    "converting via image.save_render")
    fd, tmp = tempfile.mkstemp(prefix="imm_img_", suffix=".png")
    os.close(fd)
    try:
        img.save_render(filepath=tmp)
        with open(tmp, "rb") as fh:
            data = fh.read()
    except Exception as ex:
        raise ExportError(f"{owner}: could not convert image {img.name!r} "
                          f"to PNG: {ex}")
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    fmt = _image_magic_format(data)
    if fmt is None or not data:
        raise ExportError(f"{owner}: could not obtain PNG/JPEG bytes for "
                          f"image {img.name!r}")
    return (fmt, data)


# ---------------------------------------------------------------------------
# sound assets

def _sound_source_path(snd, obj_name, tmp_paths):
    """Absolute path of the speaker's sound (unpacking packed data)."""
    data = None
    try:
        if snd.packed_file is not None:
            data = bytes(snd.packed_file.data)
    except Exception:
        data = None
    if data is not None:
        ext = (_audio_magic_ext(data)
               or os.path.splitext(bpy.path.basename(snd.filepath or ""))[1]
               or ".wav")
        fd, tmp = tempfile.mkstemp(prefix="imm_audio_", suffix=ext)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        tmp_paths.append(tmp)
        return tmp
    path = bpy.path.abspath(snd.filepath or "")
    if not path or not os.path.isfile(path):
        raise ExportError(f"{obj_name}: sound file {snd.filepath!r} not found "
                          "and not packed")
    return path


def _build_sound_impl(obj, audio_codec, tmp_paths, warnings):
    speaker = obj.data
    spatial = _parse_enum(obj, "imm_sound_spatial", _SPATIAL_STRINGS,
                          (0, 1, 2), 2, obj.name, warnings)
    gain = _parse_float(obj, "imm_sound_gain", float(speaker.volume), clamp_min=0.0)
    is_looping = _parse_bool(obj, "imm_sound_loop", False)
    default_atten = 2 if spatial == 2 else 0  # Logarithmic for positional
    atten_type = _parse_enum(obj, "imm_atten_type", _ATTENUATION_STRINGS,
                             (0, 1, 2), default_atten, obj.name, warnings)
    atten_min = _parse_float(obj, "imm_atten_min", 1.0, clamp_min=0.0)
    dmax = float(speaker.distance_max)
    default_atten_max = dmax if dmax > 0.0 else 10.0
    atten_max = _parse_float(obj, "imm_atten_max", default_atten_max, clamp_min=0.0)

    modifier = None
    mval = obj.get("imm_modifier_type", None)
    if mval is not None:
        mtype = _parse_enum(obj, "imm_modifier_type", _MODIFIER_STRINGS,
                            (0, 1, 2), 0, obj.name, warnings)
        if mtype == 1:  # DirectionalCone (angleIn, angleBand, attenOut)
            angle_in = _parse_float(obj, "imm_modifier_angle_in",
                                    math.degrees(float(speaker.cone_angle_inner)))
            band_default = math.degrees(
                max(0.0, float(speaker.cone_angle_outer)
                    - float(speaker.cone_angle_inner)))
            angle_band = _parse_float(obj, "imm_modifier_angle_band",
                                      band_default, clamp_min=0.0)
            atten_out = _parse_float(obj, "imm_modifier_atten_out",
                                     float(speaker.cone_volume_outer))
            modifier = SoundModifier(type_=ModifierType.DIRECTIONAL_CONE,
                                     cone=(angle_in, angle_band, atten_out))
        elif mtype == 2:  # DirectionalFrus (angleInX, angleInY, angleBand, attenOut)
            angle_in_x = _parse_float(obj, "imm_modifier_angle_in_x", 90.0)
            angle_in_y = _parse_float(obj, "imm_modifier_angle_in_y", 90.0)
            angle_band = _parse_float(obj, "imm_modifier_angle_band", 45.0,
                                      clamp_min=0.0)
            atten_out = _parse_float(obj, "imm_modifier_atten_out", 0.0)
            modifier = SoundModifier(type_=ModifierType.DIRECTIONAL_FRUS,
                                     frus=(angle_in_x, angle_in_y, angle_band,
                                           atten_out))

    source = _sound_source_path(speaker.sound, obj.name, tmp_paths)
    fmt, channels, blob = encode_audio(source, audio_codec)
    if fmt != AssetFormat.OPUS:
        channels = None
    return LayerSound(spatial_type=spatial, gain=gain, is_looping=is_looping,
                      attenuation=(AttenuationType(atten_type), atten_min,
                                   atten_max),
                      modifier=modifier, asset_format=fmt,
                      num_channels=channels, audio_bytes=blob)


# ---------------------------------------------------------------------------
# spawn area

def _build_spawn_impl(obj, warnings):
    volume = _parse_enum(obj, "imm_spawn_volume", _SPAWN_VOLUME_STRINGS,
                         (0, 1), 0, obj.name, warnings)
    radius = _parse_float(obj, "imm_spawn_radius", 2.0)
    if radius <= 0.0:
        warnings.append(f"{obj.name}: 'imm_spawn_radius' must be > 0, using 2.0")
        radius = 2.0
    box_min = _parse_vec3(obj, "imm_spawn_box_min", (-1.0, -1.0, -1.0),
                          obj.name, warnings)
    box_max = _parse_vec3(obj, "imm_spawn_box_max", (1.0, 1.0, 1.0),
                          obj.name, warnings)
    box = (box_min[0], box_max[0], box_min[1], box_max[1], box_min[2], box_max[2])
    translate = (_parse_bool(obj, "imm_spawn_translate_x", True),
                 _parse_bool(obj, "imm_spawn_translate_y", True),
                 _parse_bool(obj, "imm_spawn_translate_z", True))
    # int 0 -> EYE (1), int 1 -> FLOOR (0); strings 'EYE'/'FLOOR' case-insensitive
    tval = obj.get("imm_spawn_tracking", None)
    if (isinstance(tval, (int, float)) and not isinstance(tval, bool)
            and int(tval) in (0, 1)):
        tracking = 1 if int(tval) == 0 else 0
    else:
        tracking = _parse_enum(obj, "imm_spawn_tracking", _TRACKING_STRINGS,
                               (0, 1), 1, obj.name, warnings)

    thumbnail = None
    thumb_fmt = AssetFormat.PNG
    tpath = obj.get("imm_spawn_thumbnail", None)
    if tpath:
        path = bpy.path.abspath(str(tpath))
        try:
            with open(path, "rb") as fh:
                thumb = fh.read()
        except OSError as ex:
            raise ExportError(f"{obj.name}: spawn thumbnail {tpath!r} "
                              f"unreadable: {ex}")
        fmt = _image_magic_format(thumb)
        if fmt is None:
            raise ExportError(f"{obj.name}: spawn thumbnail {tpath!r} is "
                              "not a PNG/JPEG file")
        thumb_fmt = fmt
    return LayerSpawnArea(version=2, volume_type=volume,
                          sphere=(0.0, 0.0, 0.0, radius), box=box,
                          translate=translate, tracking=SpawnTracking(tracking),
                          thumbnail_format=thumb_fmt, thumbnail_bytes=thumbnail)


# ---------------------------------------------------------------------------
# main build

def build_sequence(context, selected_only: bool = False, bake_animation: bool = True,
                   audio_codec: str = "AUTO"):
    """Build an ``imm.document.Sequence`` from the current Blender scene.

    Returns (Sequence, warnings: list[str]); raises ExportError on invalid
    input.  Never modifies scene data except for stepping frames while
    sampling (the original frame is restored).
    """
    if hasattr(context, 'view_layer') and context.view_layer is not None \
            and hasattr(context.view_layer, 'update'):
        try:
            context.view_layer.update()
        except Exception:
            pass

    scene = context.scene
    render = scene.render
    warnings = []
    tmp_paths = []
    original_frame = scene.frame_current

    try:
        # --- frame rate / timeline validation ------------------------------
        if render.fps_base != 1.0:
            raise ExportError(
                f"unsupported frame rate base {render.fps_base:g} "
                "(only fps_base 1.0 is supported)")
        fps = int(render.fps)
        if fps <= 0 or not tick.is_framerate_allowed(fps):
            allowed = [str(v) for v in tick.allowed_framerates() if v >= 24][:10]
            raise ExportError(
                f"unsupported frame rate {render.fps} (allowed: e.g. "
                + ", ".join(allowed) + ")")
        frame_start = int(scene.frame_start)
        frame_end = int(scene.frame_end)
        if frame_end < frame_start:
            raise ExportError(
                f"invalid frame range {frame_start}..{frame_end} "
                "(frame_end must be >= frame_start)")
        num_frames = frame_end - frame_start + 1
        tick_per_frame = tick.TICKS_PER_SECOND // fps

        def frame_ticks(f: int) -> int:
            return (f - frame_start) * tick_per_frame

        # --- candidate objects ----------------------------------------------
        candidates = _collect_candidates(context, selected_only)
        exported = []           # [(obj, kind)] in view-layer order
        exported_set = set()
        for o in candidates:
            kind, warn = _classify(o)
            if warn:
                warnings.append(warn)
            if kind is None:
                continue
            exported.append((o, kind))
            exported_set.add(o)
        if not exported:
            raise ExportError(
                "no exportable objects found"
                + (" in the selection" if selected_only else "")
                + " (supported: EMPTY, GREASEPENCIL, SPEAKER, CAMERA, "
                  "MESH with 'imm_picture')")

        kinds = {o: k for (o, k) in exported}
        parent_obj = {}
        for (o, _k) in exported:
            parent_obj[o] = _nearest_exported_ancestor(o, exported_set)

        # --- evaluate frame_start --------------------------------------------
        scene.frame_set(frame_start)
        context.view_layer.update()

        base_mlocal = {}
        for (o, _k) in exported:
            anc = parent_obj[o]
            mw = o.matrix_world
            base_mlocal[o] = (anc.matrix_world.inverted() @ mw
                              if anc is not None else mw.copy())

        # camera position in each GP object's local space (view direction
        # for stroke normals; evaluated once at frame_start)
        cam_mw = scene.camera.matrix_world.copy() if scene.camera is not None else None
        cam_local_by_obj = {}
        has_gp = any(k == "PAINT" for (_o, k) in exported)
        if has_gp and cam_mw is None:
            warnings.append("no scene camera: paint strokes use the constant "
                            "(0, 0, 1) view direction fallback")
        for (o, k) in exported:
            if k == "PAINT":
                if cam_mw is not None:
                    cl = o.matrix_world.inverted() @ cam_mw.translation
                    cam_local_by_obj[o] = (float(cl[0]), float(cl[1]), float(cl[2]))
                else:
                    cam_local_by_obj[o] = None

        # --- paint impls (content in object-local coordinates) ---------------
        paint_impls = {}  # obj -> [(gp_layer_name, gp_layer_opacity, LayerPaint)]
        for (o, k) in exported:
            if k != "PAINT":
                continue
            impls = []
            for gp_layer in o.data.layers:
                gp_name = _gp_layer_name(gp_layer)
                gp_opacity = _clamp01(float(gp_layer.opacity))
                lp = _build_paint_impl(gp_layer, o, fps, frame_start, num_frames,
                                       cam_local_by_obj.get(o), warnings)
                impls.append((gp_name, gp_opacity, lp))
            paint_impls[o] = impls

        # --- animation detection & transform sampling -------------------------
        animated = []
        for (o, _k) in exported:
            ad = o.animation_data
            if ad is None:
                continue
            try:
                has_tracks = len(ad.nla_tracks) > 0
            except Exception:
                has_tracks = False
            try:
                has_drivers = len(ad.drivers) > 0
            except Exception:
                has_drivers = False
            if ad.action is not None or has_tracks or has_drivers:
                animated.append(o)

        samples = {o: [] for o in animated}
        if animated and bake_animation:
            for f in range(frame_start, frame_end + 1):
                scene.frame_set(f)
                context.view_layer.update()
                for o in animated:
                    anc = parent_obj[o]
                    if anc is not None:
                        m_local = anc.matrix_world.inverted() @ o.matrix_world
                    else:
                        m_local = o.matrix_world.copy()
                    samples[o].append(_trans_from_blender(m_local))
            scene.frame_set(frame_start)
            context.view_layer.update()
        elif animated:
            warnings.append("bake_animation is off: animated objects are "
                            "exported at their frame_start transforms")
            for o in animated:
                samples[o] = [_trans_from_blender(base_mlocal[o])]

        # --- sequence ----------------------------------------------------------
        bg_prop = scene.get("imm_background", None)
        if bg_prop is not None:
            bg = _parse_vec3(scene, "imm_background", (0.0, 0.0, 0.0),
                             "scene", warnings)
        elif scene.world is not None:
            bg = tuple(float(c) for c in scene.world.color)
        else:
            bg = (0.0, 0.0, 0.0)

        seq = Sequence(type_=SequenceType.ANIMATED, caps=0,
                       requirements=(0, 0, 0, 0), background_color=bg,
                       frame_rate=fps)
        root = seq.root
        root.is_timeline = True
        root.duration = num_frames * tick_per_frame
        root.max_repeat_count = 0
        root.opacity = 1.0
        root.add_key(0, AnimProperty.VISIBILITY, True, Interpolation.NONE)

        children_map = {}
        for (o, _k) in exported:
            children_map.setdefault(parent_obj[o], []).append(o)

        key_layer = {}      # obj -> layer carrying its transform (keys)
        primary_layer = {}  # obj -> its "main" layer (spawn lookup)

        def obj_opacity(o):
            return _parse_float(o, "imm_opacity", 1.0, clamp_min=0.0, clamp_max=1.0)

        def fill_impl(layer, o, kind):
            if kind == "PICTURE":
                img = _resolve_picture_image(o, warnings)
                fmt, blob = _load_image_asset(img, o.name, warnings)
                ptype = _parse_enum(o, "imm_picture_type", _PICTURE_TYPE_STRINGS,
                                    (0, 1, 2, 3, 4), 0, o.name, warnings)
                layer.impl = LayerPicture(
                    picture_type=ptype,
                    is_viewer_locked=_parse_bool(o, "imm_viewer_locked", False),
                    asset_format=fmt, image_bytes=blob)
            elif kind == "SOUND":
                layer.impl = _build_sound_impl(o, audio_codec, tmp_paths, warnings)
            elif kind == "SPAWNAREA":
                layer.impl = _build_spawn_impl(o, warnings)

        def emit(parent_layer, parent_o):
            for o in children_map.get(parent_o, ()):
                kind = kinds[o]
                t0 = _trans_from_blender(base_mlocal[o])
                if kind == "PAINT":
                    group = seq.create_layer(parent_layer, LayerType.GROUP,
                                             o.name, transform=t0,
                                             opacity=obj_opacity(o))
                    group.add_key(0, AnimProperty.VISIBILITY, True,
                                  Interpolation.NONE)
                    key_layer[o] = group
                    primary_layer[o] = group
                    for (gp_name, gp_opacity, lp) in paint_impls.get(o, ()):
                        paint = seq.create_layer(group, LayerType.PAINT,
                                                 gp_name, opacity=gp_opacity)
                        paint.add_key(0, AnimProperty.VISIBILITY, True,
                                      Interpolation.NONE)
                        paint.impl = lp
                    emit(group, o)
                elif kind == "GROUP":
                    layer = seq.create_layer(parent_layer, LayerType.GROUP,
                                             o.name, transform=t0,
                                             opacity=obj_opacity(o))
                    layer.add_key(0, AnimProperty.VISIBILITY, True,
                                  Interpolation.NONE)
                    key_layer[o] = layer
                    primary_layer[o] = layer
                    emit(layer, o)
                else:
                    if children_map.get(o):
                        group = seq.create_layer(parent_layer, LayerType.GROUP,
                                                 o.name, transform=t0,
                                                 opacity=obj_opacity(o))
                        group.add_key(0, AnimProperty.VISIBILITY, True,
                                      Interpolation.NONE)
                        key_layer[o] = group
                        content = seq.create_layer(
                            group, _KIND_LAYER_TYPE[kind],
                            "{} ({})".format(o.name, _KIND_LABEL[kind]),
                            opacity=1.0)
                        content.add_key(0, AnimProperty.VISIBILITY, True,
                                        Interpolation.NONE)
                        primary_layer[o] = content
                        fill_impl(content, o, kind)
                        emit(group, o)
                    else:
                        layer = seq.create_layer(parent_layer,
                                                 _KIND_LAYER_TYPE[kind],
                                                 o.name, transform=t0,
                                                 opacity=obj_opacity(o))
                        layer.add_key(0, AnimProperty.VISIBILITY, True,
                                      Interpolation.NONE)
                        key_layer[o] = layer
                        primary_layer[o] = layer
                        fill_impl(layer, o, kind)

        emit(root, None)

        # --- baked transform keys ----------------------------------------------
        for o in animated:
            if not bake_animation:
                continue
            s = samples[o]
            if not s or _trans_all_equal(s):
                continue  # static despite animation data
            layer = key_layer.get(o)
            if layer is None:
                continue
            layer.transform = s[0].copy()
            prev_q = s[0].rotation
            for i, t in enumerate(s):
                key_val = t.copy()
                q = t.rotation
                dot = (prev_q.x * q.x + prev_q.y * q.y
                       + prev_q.z * q.z + prev_q.w * q.w)
                if dot < 0.0:
                    key_val.rotation = _quat_negated(q)
                layer.add_key(frame_ticks(frame_start + i),
                              AnimProperty.TRANSFORM, key_val,
                              Interpolation.LINEAR)
                prev_q = key_val.rotation

        # --- initial spawn area --------------------------------------------------
        chosen = None
        for (o, k) in exported:
            if k == "SPAWNAREA" and o.get("imm_initial_spawn", False):
                chosen = primary_layer[o]
                break
        if chosen is None:
            for (o, k) in exported:
                if k == "SPAWNAREA":
                    chosen = primary_layer[o]
                    break
        if chosen is None:
            spawn = seq.create_layer(root, LayerType.SPAWNAREA, "NewSpawnArea0",
                                     transform=Trans3d.translate((0.0, 1.6, 0.0)))
            spawn.add_key(0, AnimProperty.VISIBILITY, True, Interpolation.NONE)
            spawn.impl = LayerSpawnArea(
                version=2, volume_type=0, sphere=(0.0, 0.0, 0.0, 2.0),
                translate=(True, True, True), tracking=SpawnTracking.EYE,
                thumbnail_format=AssetFormat.PNG, thumbnail_bytes=None)
            chosen = spawn
            warnings.append("no SpawnArea/camera objects exported: synthesized "
                            "default spawn area 'NewSpawnArea0'")
        seq.set_initial_spawn_area(chosen)

        # --- requirements (rough estimates; the importer skips Performa) -------
        seq.requirements = _estimate_requirements(seq)

        return (seq, warnings)
    finally:
        for p in tmp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass
        try:
            scene.frame_set(original_frame)
            context.view_layer.update()
        except Exception:
            pass


def _trans_all_equal(samples) -> bool:
    first = samples[0]
    return all(_trans_close(first, t) for t in samples[1:])


def _estimate_requirements(seq: Sequence):
    max_memory = 0
    max_triangles = 0
    visual = 0
    sound_count = 0
    for la in seq.all_layers():
        if la.type == LayerType.PICTURE and la.impl is not None:
            max_memory += len(la.impl.image_bytes)
            visual += 1
        elif la.type == LayerType.SOUND and la.impl is not None:
            max_memory += len(la.impl.audio_bytes)
            sound_count += 1
        elif la.type == LayerType.PAINT and la.impl is not None:
            visual += 1
            for drawing in la.impl.drawings:
                for ele in drawing.elements:
                    n = len(ele.points)
                    if n < 2:
                        continue
                    max_memory += n * 40
                    max_triangles += _TRI_LUT[int(ele.brush)] * (n - 1) * 2
        elif (la.type == LayerType.SPAWNAREA and la.impl is not None
                and la.impl.thumbnail_bytes):
            max_memory += len(la.impl.thumbnail_bytes)
    return (max(0, int(max_memory)), max(0, int(visual) * 4),
            max(0, int(max_triangles)), max(0, int(sound_count)))


def export_scene(context, filepath: str, selected_only: bool = False,
                 bake_animation: bool = True, audio_codec: str = "AUTO") -> dict:
    """Build the sequence from ``context`` and write an ``.imm`` file.

    Returns a stats dict; raises ExportError on invalid input.
    """
    _AUDIO_CACHE.clear()
    seq, warnings = build_sequence(context, selected_only=selected_only,
                                   bake_animation=bake_animation,
                                   audio_codec=audio_codec)
    for w in warnings:
        print("[imm] warning:", w, flush=True)
    try:
        export_to_file(seq, filepath)
    except ValueError as ex:
        # e.g. paint encoding overflow on degenerate/extreme stroke data
        raise ExportError(f"export failed for {filepath!r}: {ex}")
    scene = context.scene
    fps = int(scene.render.fps)
    frames = int(scene.frame_end) - int(scene.frame_start) + 1
    counts = {"Group": 0, "Paint": 0, "Picture": 0, "Sound": 0, "SpawnArea": 0}
    audio_counts = {"opus": 0, "ogg": 0, "wav": 0}
    for la in seq.all_layers():
        label = _LAYER_COUNT_LABELS.get(la.type, la.type.name)
        counts[label] = counts.get(label, 0) + 1
        if la.type == LayerType.SOUND and la.impl is not None:
            name = la.impl.asset_format.name.lower()
            audio_counts[name] = audio_counts.get(name, 0) + 1
    spawn = seq.initial_spawn_area
    return {
        "filepath": filepath,
        "bytes": os.path.getsize(filepath),
        "frames": frames,
        "fps": fps,
        "layers": counts,
        "spawn_area": seq.full_name(spawn) if spawn is not None else "",
        "warnings": list(warnings),
        "audio": audio_counts,
    }
