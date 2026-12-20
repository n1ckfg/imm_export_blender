"""Document model mirroring ``libImmExporter/src/document``: Sequence, Layer
and the per-type layer implementations (LayerPaint/Drawing/Element/Point,
LayerPicture, LayerSound, LayerSpawnArea).
"""

from __future__ import annotations

import enum
from typing import List, Optional, Sequence, Tuple

from .trans3d import Trans3d


class LayerType(enum.IntEnum):
    GROUP = 0
    PAINT = 1
    EFFECT = 2
    MODEL = 3
    PICTURE = 4
    SOUND = 5
    REFERENCE = 6
    INSTANCE = 7
    SPAWNAREA = 8


LAYER_TYPE_NAMES = {
    LayerType.GROUP: "Immersiv.Group",
    LayerType.PAINT: "Quill.Paint",
    LayerType.EFFECT: "Quill.Effect",
    LayerType.MODEL: "Quill.Model",
    LayerType.PICTURE: "Quill.Picture",
    LayerType.SOUND: "Quill.Sound",
    LayerType.REFERENCE: "Immersiv.Reference",
    LayerType.INSTANCE: "Immersiv.Instance",
    LayerType.SPAWNAREA: "Quill.SpawnArea",
}

TYPE_NAME_TO_LAYER_TYPE = {v: k for k, v in LAYER_TYPE_NAMES.items()}
TYPE_NAME_TO_LAYER_TYPE["Quill.Viewpoint"] = LayerType.SPAWNAREA  # legacy


class SequenceType(enum.IntEnum):
    STILL = 0
    ANIMATED = 1
    COMIC = 2


class AnimProperty(enum.IntEnum):
    VISIBILITY = 0
    OPACITY = 1
    POSITION = 2
    ROTATION = 3
    SCALE = 4
    DRAWINTIME = 5
    ACTION = 6
    LOOP = 7
    OFFSET = 8
    TRANSFORM = 9


class Interpolation(enum.IntEnum):
    NONE = 0
    LINEAR = 1
    SMOOTHSTEP = 2
    EASEIN = 3
    EASEOUT = 4
    SPLINE = 5
    AUTO = 6


class AnimAction(enum.IntEnum):
    STOP = 0
    PLAY = 1
    LOOP = 2
    MAKE_DEFAULT = 3


class PictureType(enum.IntEnum):
    IMAGE_2D = 0
    IMAGE_360_EQUIRECT_MONO = 1
    IMAGE_360_EQUIRECT_STEREO = 2
    IMAGE_360_CUBEMAP_CROSS_MONO = 3
    IMAGE_360_CUBEMAP_VSTRIP_MONO = 4


class SpatialType(enum.IntEnum):
    FLAT = 0
    AMBISONIC = 1
    POSITIONAL = 2


class AttenuationType(enum.IntEnum):
    NONE = 0
    LINEAR = 1
    LOGARITHMIC = 2


class ModifierType(enum.IntEnum):
    NONE = 0
    DIRECTIONAL_CONE = 1
    DIRECTIONAL_FRUS = 2


class SpawnTracking(enum.IntEnum):
    FLOOR = 0
    EYE = 1


class BrushSectionType(enum.IntEnum):
    POINT = 0
    SEGMENT = 1
    CIRCLE = 2
    ELLIPSE = 3
    SQUARE = 4


class VisibilityType(enum.IntEnum):
    FADE_POW2 = 0
    ALWAYS = 1


class AssetFormat(enum.IntEnum):
    NONE = 0
    PNG = 1
    JPG = 2
    WAV = 3
    OGG = 4
    OPUS = 5


class AnimKey:
    __slots__ = ("time", "value", "interpolation")

    def __init__(self, time: int, value, interpolation: Interpolation = Interpolation.NONE):
        self.time = int(time)  # piTick
        self.value = value
        self.interpolation = Interpolation(interpolation)

    def __repr__(self) -> str:
        return f"AnimKey(t={self.time}, v={self.value!r}, interp={self.interpolation.name})"


class Layer:
    def __init__(self, sequence: "Sequence", parent: Optional["Layer"], layer_id: int,
                 type_: LayerType, name: str,
                 transform: Optional[Trans3d] = None, pivot: Optional[Trans3d] = None,
                 opacity: float = 1.0, is_timeline: bool = False, duration: int = 0,
                 max_repeat_count: int = 0):
        self.sequence = sequence
        self.parent = parent
        self.id = layer_id
        self.type = LayerType(type_)
        self.name = name
        self.transform = transform if transform is not None else Trans3d.identity()
        self.pivot = pivot if pivot is not None else Trans3d.identity()
        self.opacity = float(opacity)
        self.is_timeline = bool(is_timeline)
        self.duration = int(duration)
        self.max_repeat_count = int(max_repeat_count)
        self.children: List[Layer] = []
        self.keys: dict = {}  # AnimProperty -> sorted list of AnimKey
        self.impl = None  # LayerPaint / LayerPicture / LayerSound / LayerSpawnArea / None

    # --- keys (mirrors Layer::AddKey insertion semantics) -------------------
    def add_key(self, time: int, property_: AnimProperty, value,
                interpolation: Interpolation = Interpolation.NONE) -> AnimKey:
        prop = AnimProperty(property_)
        keys = self.keys.setdefault(prop, [])
        key_index = -1
        found = False
        for i, key in enumerate(keys):
            if key.time == time:
                found = True
            if key.time >= time:
                key_index = i
                break
        if found:
            key = keys[key_index]
        else:
            key = AnimKey(time, value, interpolation)
            if key_index == -1:
                keys.append(key)
            else:
                keys.insert(key_index, key)
        key.time = int(time)
        key.value = value
        key.interpolation = Interpolation(interpolation)
        return key

    def get_num_anim_keys(self, property_: AnimProperty) -> int:
        return len(self.keys.get(AnimProperty(property_), ()))

    def get_anim_key(self, property_: AnimProperty, index: int) -> Optional[AnimKey]:
        keys = self.keys.get(AnimProperty(property_))
        if keys is None or index >= len(keys):
            return None
        return keys[index]

    def get_anim_key_at(self, property_: AnimProperty, time: int) -> Optional[AnimKey]:
        for key in self.keys.get(AnimProperty(property_), ()):
            if key.time == time:
                return key
        return None

    # --- tree ---------------------------------------------------------------
    def get_num_children(self) -> int:
        return len(self.children)

    def get_child(self, index: int) -> Optional["Layer"]:
        return self.children[index] if 0 <= index < len(self.children) else None

    def get_parent(self) -> Optional["Layer"]:
        return self.parent

    def full_name(self) -> str:
        return self.sequence.full_name(self)

    def recurse(self, visitor, level: int = 0, child_index: int = 0):
        """Pre-order visitor (visitor(layer, level, child_index))."""
        visitor(self, level, child_index)
        for i, ch in enumerate(self.children):
            ch.recurse(visitor, level + 1, i)

    def __repr__(self) -> str:
        return f"<Layer id={self.id} '{self.name}' {self.type.name}>"


# ===========================================================================
# Paint
# ===========================================================================

class Point:
    __slots__ = ("pos", "nor", "dir", "col", "tra", "wid", "wid_norm")

    def __init__(self, pos, nor=(0.0, 1.0, 0.0), dir=(0.0, 0.0, -1.0), col=(1.0, 1.0, 1.0),
                 tra: float = 1.0, wid: float = 0.01, wid_norm: Optional[int] = None):
        self.pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.nor = (float(nor[0]), float(nor[1]), float(nor[2]))
        self.dir = (float(dir[0]), float(dir[1]), float(dir[2]))
        self.col = (float(col[0]), float(col[1]), float(col[2]))
        self.tra = float(tra)
        self.wid = float(wid)
        # raw quantized width (ibits15 input) when decoded from a file; the
        # exporter uses it to re-encode the width stream bit-exactly
        self.wid_norm = wid_norm

    def __repr__(self) -> str:
        return (f"Point(pos={self.pos}, nor={self.nor}, dir={self.dir}, "
                f"col={self.col}, tra={self.tra}, wid={self.wid})")


class Element:
    """A stroke.  Points need >= 2 entries; brush may not be POINT."""

    def __init__(self, points: Sequence[Point], brush: BrushSectionType = BrushSectionType.SEGMENT,
                 visible: VisibilityType = VisibilityType.ALWAYS):
        self.points: List[Point] = list(points)
        self.brush = BrushSectionType(brush)
        self.visible = VisibilityType(visible)

    def compute_bbox(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Component-wise min/max over all points of pos +- wid (wid is half-width).

        Mirrors Element::ComputeBoundingBox (without the per-point len/tim).
        """
        if not self.points:
            return ((1e20, 1e20, 1e20), (-1e20, -1e20, -1e20))
        mn = [1e20, 1e20, 1e20]
        mx = [-1e20, -1e20, -1e20]
        for p in self.points:
            for c in range(3):
                lo = p.pos[c] - p.wid
                hi = p.pos[c] + p.wid
                if lo < mn[c]:
                    mn[c] = lo
                if hi > mx[c]:
                    mx[c] = hi
        return (tuple(mn), tuple(mx))

    def __repr__(self) -> str:
        return f"<Element {len(self.points)}pts brush={self.brush.name} vis={self.visible.name}>"


class Drawing:
    def __init__(self, elements: Optional[Sequence[Element]] = None):
        self.elements: List[Element] = list(elements) if elements is not None else []

    def get_num_elements(self) -> int:
        return len(self.elements)

    def compute_bounding_box(self):
        mn = [1e20, 1e20, 1e20]
        mx = [-1e20, -1e20, -1e20]
        any_valid = False
        for ele in self.elements:
            if not ele.points:
                continue
            any_valid = True
            (emn, emx) = ele.compute_bbox()
            for c in range(3):
                mn[c] = min(mn[c], emn[c])
                mx[c] = max(mx[c], emx[c])
        if not any_valid:
            return None
        return (tuple(mn), tuple(mx))

    def find_biggest_stroke(self) -> float:
        """``Drawing::FindBiggestStroke``: max over elements of the largest
        bbox extent."""
        biggest = 0.0
        for ele in self.elements:
            if not ele.points:
                continue
            (mn, mx) = ele.compute_bbox()
            for c in range(3):
                biggest = max(biggest, mx[c] - mn[c])
        if biggest <= 0.0:
            biggest = 1.0  # guard: C++ would divide by zero
        return biggest

    def __repr__(self) -> str:
        return f"<Drawing {len(self.elements)} elements>"


class LayerPaint:
    def __init__(self, version: int = 1, fps_num: int = 24, fps_den: int = 1,
                 max_repeat_count: int = 1):
        self.version = int(version)
        self.fps_num = int(fps_num)
        self.fps_den = int(fps_den)
        self.max_repeat_count = int(max_repeat_count)
        self.drawings: List[Drawing] = []
        self.frame_to_drawing: List[int] = []

    def add_drawing(self, drawing: Drawing) -> int:
        self.drawings.append(drawing)
        return len(self.drawings) - 1

    def add_frame(self, drawing_id: int) -> None:
        self.frame_to_drawing.append(int(drawing_id))

    def set_frame(self, frame: int, drawing_id: int) -> None:
        if frame >= len(self.frame_to_drawing) or drawing_id >= len(self.drawings):
            return
        self.frame_to_drawing[frame] = int(drawing_id)

    def get_num_drawings(self) -> int:
        return len(self.drawings)

    def get_num_frames(self) -> int:
        return len(self.frame_to_drawing)


# ===========================================================================
# Picture
# ===========================================================================

class LayerPicture:
    def __init__(self, picture_type: PictureType = PictureType.IMAGE_2D,
                 is_viewer_locked: bool = False,
                 asset_format: AssetFormat = AssetFormat.JPG,
                 image_bytes: bytes = b""):
        self.picture_type = PictureType(picture_type)
        self.is_viewer_locked = bool(is_viewer_locked)
        self.asset_format = AssetFormat(asset_format)
        self.image_bytes = bytes(image_bytes)


# ===========================================================================
# Sound
# ===========================================================================

class SoundModifier:
    def __init__(self, type_: ModifierType = ModifierType.NONE,
                 cone=(0.0, 0.0, 0.0), frus=(0.0, 0.0, 0.0, 0.0)):
        self.type = ModifierType(type_)
        # cone: (angleIn, angleBand, attenOut); frus: (angleInX, angleInY, angleBand, attenOut)
        self.cone = tuple(float(v) for v in cone)
        self.frus = tuple(float(v) for v in frus)


class LayerSound:
    def __init__(self, spatial_type: SpatialType = SpatialType.FLAT, gain: float = 1.0,
                 is_looping: bool = False,
                 attenuation: Sequence[float] = (AttenuationType.NONE, 0.1, 0.5),
                 modifier: Optional[SoundModifier] = None,
                 asset_format: AssetFormat = AssetFormat.OPUS,
                 num_channels: Optional[int] = None, audio_bytes: bytes = b""):
        self.spatial_type = SpatialType(spatial_type)
        self.gain = float(gain)
        self.is_looping = bool(is_looping)
        att = tuple(attenuation)
        self.attenuation = (AttenuationType(att[0]), float(att[1]), float(att[2]))
        self.modifier = modifier if modifier is not None else SoundModifier()
        self.asset_format = AssetFormat(asset_format)
        self.num_channels = num_channels
        self.audio_bytes = bytes(audio_bytes)


# ===========================================================================
# SpawnArea
# ===========================================================================

class LayerSpawnArea:
    def __init__(self, version: int = 2,
                 volume_type: int = 0,  # 0 Sphere, 1 Box
                 sphere: Sequence[float] = (0.0, 1.0, 0.0, 2.0),
                 box: Sequence[float] = (-1.0, 1.0, 0.0, 2.0, -1.0, 1.0),
                 translate: Sequence[bool] = (True, True, True),
                 tracking: SpawnTracking = SpawnTracking.EYE,
                 thumbnail_format: AssetFormat = AssetFormat.JPG,
                 thumbnail_bytes: Optional[bytes] = None):
        self.version = int(version)
        self.volume_type = int(volume_type)  # 0 sphere, 1 box
        self.sphere = tuple(float(v) for v in sphere)  # (cx, cy, cz, r)
        self.box = tuple(float(v) for v in box)  # (minX, maxX, minY, maxY, minZ, maxZ)
        self.translate = tuple(bool(v) for v in translate)
        self.tracking = SpawnTracking(tracking)
        self.thumbnail_format = AssetFormat(thumbnail_format)
        self.thumbnail_bytes = thumbnail_bytes  # None => exporter writes fallback PNG


# ===========================================================================
# Sequence
# ===========================================================================

class Sequence:
    def __init__(self, type_: SequenceType = SequenceType.ANIMATED, caps: int = 0,
                 requirements: Sequence[int] = (0, 0, 0, 0),
                 background_color: Sequence[float] = (0.0, 0.0, 0.0),
                 frame_rate: int = 24, root_name: Optional[str] = None):
        self.type = SequenceType(type_)
        self.caps = int(caps) & 0xFFFF
        self.requirements = tuple(int(v) for v in requirements)
        self.background_color = tuple(float(v) for v in background_color)
        self.frame_rate = int(frame_rate)
        self._layers: List[Layer] = []
        self.initial_spawn_area: Optional[Layer] = None
        self.root: Optional[Layer] = None
        self.root = self.create_layer(
            None, LayerType.GROUP, root_name if root_name is not None else "Root")

    # --- layers -------------------------------------------------------------
    def create_layer(self, parent: Optional[Layer], type_: LayerType, name: str,
                     transform: Optional[Trans3d] = None, pivot: Optional[Trans3d] = None,
                     opacity: float = 1.0, is_timeline: bool = False, duration: int = 0,
                     max_repeat_count: int = 0) -> Layer:
        layer_id = len(self._layers)
        layer = Layer(self, parent, layer_id, LayerType(type_), name, transform, pivot,
                      opacity, is_timeline, duration, max_repeat_count)
        self._layers.append(layer)
        if parent is not None:
            parent.children.append(layer)
        elif layer is not self.root and self.root is not None:
            # creating a second parentless layer is not supported by the format
            raise ValueError("only the root layer may have no parent")
        if layer.type == LayerType.PAINT:
            layer.impl = LayerPaint(fps_num=self.frame_rate)
        elif layer.type == LayerType.PICTURE:
            layer.impl = LayerPicture()
        elif layer.type == LayerType.SOUND:
            layer.impl = LayerSound()
        elif layer.type == LayerType.SPAWNAREA:
            layer.impl = LayerSpawnArea()
        else:
            layer.impl = None
        return layer

    def get_layer(self, layer_id: int) -> Optional[Layer]:
        return self._layers[layer_id] if 0 <= layer_id < len(self._layers) else None

    def get_num_layers(self) -> int:
        return len(self._layers)

    def all_layers(self) -> Tuple[Layer, ...]:
        return tuple(self._layers)

    def full_name(self, layer: Layer) -> str:
        """Mirrors ``Layer::iCalcFullName``: root name + '/'-separated path."""
        stack = []
        la = layer
        while la is not None:
            stack.append(la)
            la = la.parent
        stack.reverse()
        return "/".join(la.name for la in stack)

    def find_layer_by_full_name(self, name: str) -> Optional[Layer]:
        for la in self._layers:
            if self.full_name(la) == name:
                return la
        return None

    def set_initial_spawn_area(self, layer: Optional[Layer]) -> None:
        self.initial_spawn_area = layer

    # --- info (mirrors Sequence::GetInfo) ------------------------------------
    def get_info(self) -> Tuple[SequenceType, bool, int]:
        """Returns (type, hasSound, numSpawnAreas)."""
        has_animation = False
        has_sound = False
        num_sa = 0

        def visit(layer: Layer, level: int, child_index: int) -> None:
            nonlocal has_animation, has_sound, num_sa
            t = layer.type
            if t != LayerType.SPAWNAREA and (
                    layer.get_num_anim_keys(AnimProperty.VISIBILITY) > 1
                    or layer.get_num_anim_keys(AnimProperty.OPACITY) > 1
                    or layer.get_num_anim_keys(AnimProperty.TRANSFORM) > 1):
                has_animation = True
            if t == LayerType.PAINT:
                if layer.impl is not None and layer.impl.get_num_drawings() > 1:
                    has_animation = True
            elif t == LayerType.SOUND:
                has_sound = True
            elif t == LayerType.SPAWNAREA:
                num_sa += 1

        self.root.recurse(visit)

        o_type = SequenceType.ANIMATED if has_animation else SequenceType.STILL
        if self.root.get_num_anim_keys(AnimProperty.ACTION) > 0:
            o_type = SequenceType.COMIC
        return (o_type, has_sound, num_sa)
