# Blender → IMM mapping reference (Phase B add-on)

How `blender_export.py` maps a Blender 5.2 scene onto the IMM document model.
Blender is Z-up; IMM is Y-up.  1 Blender unit = 1 meter; time is `imm.tick`
ticks (12600 per second, exact framerates only).

## Coordinate conversion

Constant conversion matrix `C` (standard column-vector math matrix):

```
C = [[1, 0, 0, 0],
     [0, 0, 1, 0],
     [0,-1, 0, 0],
     [0, 0, 0, 1]]        C @ (x, y, z, 1) = (x, z, -y, 1)   det(C) = 1
```

The conversion is applied **at the layer-transform level only**:

```
M_local         = ancestor.matrix_world.inverted() @ obj.matrix_world
layer.transform = trans3d.from_matrix(C @ M_local)
```

`ancestor` is the nearest **exported** ancestor object (walking `obj.parent`),
or world space if none.  Content data — grease-pencil stroke points, spawn
volume numbers, picture quad axes — stays in **raw Blender object-local
coordinates** (no per-point axis conversion).  The IMM layer tree composes the
Y-up transforms afterwards.

Notes:

* `Trans3d.from_matrix` uses `getScaleAverage` (uniform scale estimate) and a
  negative determinant → flip X; non-uniform object scale is therefore
  approximated by a uniform scale.
* Layer `pivot` is identity for all layers.
* Transforms are read after `scene.frame_set(f)` + `context.view_layer.update()`.

## Frame rate & timeline

| IMM field | Source |
|---|---|
| `fps` | `scene.render.fps` (requires `fps_base == 1.0` and `tick.is_framerate_allowed(fps)`, i.e. fps divides 12600 — 24, 25, 30, 60, …) |
| ticks per frame | `12600 // fps` |
| `ticks(f)` | `(f - frame_start) * (12600 // fps)` |
| Root duration | `num_frames * ticks_per_frame`, `max_repeat_count = 0` (loop), `is_timeline = True` |
| every layer | explicit `Visibility = true` key at t=0 (`Interpolation.NONE`) |
| animated objects | `Transform` key at every frame, `Interpolation.LINEAR`, no dedup, quaternion sign kept continuous (negate `q` when `dot(q_prev, q) < 0`) |

An object counts as animated when `obj.animation_data` exists and has an
`action`, NLA tracks or drivers.  With *Bake Animation* off, animated objects
are exported at their `frame_start` transform with no keys.

## Object → layer mapping

Objects are taken in `context.view_layer.objects` order (or filtered by
selection with *Selected Only*), skipping invisible and `hide_render` objects.

| Blender object | IMM layer(s) | Notes |
|---|---|---|
| EMPTY + `imm_image` prop | Picture | image datablock named by the prop |
| EMPTY (otherwise) | Group | |
| MESH + truthy `imm_picture` | Picture | mesh geometry is ignored (IMM has no Model3d serializer); image from `imm_image` or the first image-texture node |
| GREASEPENCIL | Group `obj.name` + one Paint child per GP layer | Paint layer opacity = GP layer opacity; children of the GP object hang under the group |
| SPEAKER | Sound | skipped with warning when no sound datablock |
| CAMERA | SpawnArea | |
| anything else | skipped | warning, descendants re-parent to the nearest exported ancestor (or Root) |

A non-Group layer that has exported children is wrapped: an auto-Group named
`obj.name` (transform = object transform, opacity = `imm_opacity`) holding the
object's layer as `"<obj> (<Kind>)"` with identity transform, followed by the
children (children keep their transforms relative to the object).

Root layer: Group named `Root`, identity transform, opacity 1.

## Grease Pencil → Paint layer

* Scene frame `f` maps to the GP frame with the greatest `frame_number <= f`;
  each distinct GP frame becomes one `Drawing` (in order of first use); frames
  before the first GP frame map to a shared empty drawing.
* `LayerPaint(version=1, fps_num=fps, fps_den=1, max_repeat_count=1)`.
* Per stroke: cyclic strokes append the first point to close the loop; strokes
  with < 2 points (or non-finite positions) are skipped; fully degenerate
  strokes (identical points, zero width) are skipped with a warning.
* Point mapping (object-local coords):

| GP point | IMM Point |
|---|---|
| `position` | `pos` (no axis conversion) |
| `radius` | `wid` (half-width, clamped ≥ 0) |
| `vertex_color.rgb` | `col` (clamped 0..1) |
| `vertex_color.a * point.opacity` | `tra` (clamped 0..1) |
| — | `nor`: cross(tangent, toCamera), fallbacks per `Element::ComputeTangent` |
| — | `dir`: toCamera (unused: elements use `VisibilityType.ALWAYS`) |

* Tangent: forward/backward difference to the first point ≥ 1e-7 away, averaged
  and normalized; fallback `normalize(last - first + (1e-6, 2e-6, 3e-6))`, then
  `(0, 0, 1)`.
* toCamera: camera position in the GP object's local space (evaluated at
  `frame_start`); without a scene camera, constant `(0, 0, 1)`.
* Brush: `BrushSectionType.CIRCLE` (round cross-section), `visible = ALWAYS`
  (dir streams stay empty in the file).

## Picture layer

* Bytes: `img.packed_file.data` if packed, else
  `bpy.path.abspath(img.filepath)`; container detected by magic (PNG
  `\x89PNG\r\n\x1a\n` → `AssetFormat.PNG`, JPEG `\xff\xd8\xff` →
  `AssetFormat.JPG`).  Other formats are converted through
  `img.save_render(...)` to PNG (documented fallback; prefer PNG/JPG sources).
* Local geometry (implicit in IMM; scale the object to size it): an Image2D
  quad spans local `x ∈ [-ar, ar]`, `y ∈ [-1, 1]`, `z ≈ 0` facing +Z with
  `ar = width / height` of the image.
* An empty-image cannot be read through the 5.2 Python API, so pictures are
  mapped explicitly: an Empty with the `imm_image` property, or a Mesh with
  `imm_picture` truthy.

## Sound layer

* Source: `sound.packed_file.data` (unpacked to a temp file for ffmpeg) or
  `bpy.path.abspath(sound.filepath)` (must exist).
* Encoding (`encode_audio`, results cached per (path, codec)):
  - `AUTO`: OPUS → OGG → WAV (WAV only if the source is already RIFF/WAVE).
  - OPUS: `ffmpeg -c:a libopus -b:a 96k -f ogg pipe:1` → `AssetFormat.OPUS`,
    `num_channels` from ffprobe (default 2).
  - OGG: `-c:a libvorbis -q:a 5` → `AssetFormat.OGG`.
  - WAV: source bytes verbatim → `AssetFormat.WAV`.
  - Channels > 2 pass through as-is (ambisonic channel mapping may not match
    libopusenc family 2; prefer mono/stereo for now).

## SpawnArea layer (camera objects)

* Sphere volume: `sphere = (0, 0, 0, radius)` in layer-local space (center =
  camera origin); `Box`: from `imm_spawn_box_min`/`imm_spawn_box_max`, stored
  as `(minX, maxX, minY, maxY, minZ, maxZ)` — local Blender coords, no axis
  conversion.
* Initial spawn: a SpawnArea object with truthy `imm_initial_spawn`, else the
  first camera; if none, a default SpawnArea `NewSpawnArea0` (translate
  `(0, 1.6, 0)` = 1.6 m eye height in IMM Y-up space, sphere r = 2) is appended
  as the last child of Root.

## Sequence-level settings

| IMM field | Source |
|---|---|
| `background_color` | scene prop `imm_background` (3 floats), else `scene.world.color`, else black |
| `frame_rate` | fps (also used as paint `fpsNum`) |
| type / caps | computed by `Sequence.get_info()` at export (Animated iff any >1-key timeline or >1 drawing per paint; caps bit 1 = hasSound) |
| requirements | rough estimates: maxMemory ≈ raw asset bytes + paint points ×40; maxRenderCalls = visual layers × 4; maxTriangles = Σ `LUT[brush]·(points−1)·2` with LUT `{0:1, 1:1, 2:7, 3:7, 4:4}`; maxSoundChannels = sound layer count. The importer skips Performa. |

## Custom properties reference

| Property | On | Type | Default | Meaning |
|---|---|---|---|---|
| `imm_image` | Empty / Mesh | str (image datablock name) | — | image for a Picture layer |
| `imm_picture` | Mesh | truthy | off | mark the mesh as a picture |
| `imm_picture_type` | picture obj | int 0..4 or str | `Image2D` (0) | `Image2D`, `EquirectMono`, `EquirectStereo`, `CubemapCross`, `CubemapVstrip` (also `360_EQUIRECT`, `360_EQUIRECT_MONO`, …) |
| `imm_viewer_locked` | picture obj | bool | False | viewer-locked picture |
| `imm_opacity` | any object | float 0..1 | 1.0 | static layer opacity |
| `imm_sound_spatial` | speaker | int 0..2 / str | `Positional` (2) | `Flat` / `Ambisonic` / `Positional` |
| `imm_sound_gain` | speaker | float ≥ 0 | `speaker.volume` | sound gain |
| `imm_sound_loop` | speaker | bool | False | loop the sound |
| `imm_atten_type` | speaker | int 0..2 / str | `Logarithmic` (2) positional, `None` (0) otherwise | `None` / `Linear` / `Logarithmic` |
| `imm_atten_min` | speaker | float ≥ 0 | 1.0 | attenuation min |
| `imm_atten_max` | speaker | float ≥ 0 | `speaker.distance_max` (else 10.0) | attenuation max |
| `imm_modifier_type` | speaker | int 0..2 / str | `None` (0) | `None` / `Cone` / `Frus` |
| `imm_modifier_angle_in` | speaker | float | degrees(`cone_angle_inner`) | cone angle in |
| `imm_modifier_angle_in_x` / `_in_y` | speaker | float | 90.0 | frustum angles in |
| `imm_modifier_angle_band` | speaker | float ≥ 0 | degrees(outer−inner) / 45.0 | cone/frustum band |
| `imm_modifier_atten_out` | speaker | float | `cone_volume_outer` / 0.0 | attenuation outside |
| `imm_spawn_volume` | camera | int 0/1 / str | `SPHERE` (0) | `SPHERE` / `BOX` |
| `imm_spawn_radius` | camera | float > 0 | 2.0 | sphere radius |
| `imm_spawn_box_min` / `_max` | camera | 3 floats | ±(1,1,1) | box volume extents (local) |
| `imm_spawn_translate_x/y/z` | camera | bool | True | spawn translate flags |
| `imm_spawn_tracking` | camera | int 0/1 / str | `EYE` | `EYE` (isFloorLevel 0) / `FLOOR` (1); int 0 = Eye, 1 = Floor |
| `imm_spawn_thumbnail` | camera | str (path) | None | PNG/JPG thumbnail file |
| `imm_initial_spawn` | camera | truthy | off | prefer this SpawnArea as initial spawn |
| `imm_background` | scene | 3 floats | world color | background (linear RGB) |

String values are case-insensitive (dashes tolerated); invalid values fall
back to the default with a warning.

Images referenced only by the `imm_image` custom property have no datablock
user, so pack them or give them a fake user (`img.use_fake_user = True`) or
they are lost when the .blend file is saved and reopened.

## Known limits

* Meshes are never serialized (IMM's libImmExporter has a Model3d stub only);
  `Model`/`Effect`/`Reference`/`Instance` layers do not exist in this mapping.
* GP materials are *not* read; color comes from per-point `vertex_color`
  (× point `opacity`).  Strokes drawn without vertex-color data may decode
  with the fallback white color.
* Paint view directions are sampled once (camera at `frame_start`); animated
  cameras do not re-orient stroke normals per frame (invisible with
  `ALWAYS`-visible strokes).
* No nested timelines, no `Action`/`DrawInTime`/`KeepAlive` keys are written;
  opacity is static except when GP layer opacity says otherwise.
* Non-uniform object scale is approximated by a uniform scale
  (`trans3d.from_matrix`).
* Audio: OPUS/OGG need `ffmpeg` (+ `ffprobe` for channel counts); WAV embeds
  verbatim.  Ambisonic (>2 ch) channel mapping is passed through unchanged.
* The exporter steps scene frames while sampling; the scene's current frame is
  restored afterwards.
