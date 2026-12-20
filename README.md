# imm_export_blender

A pure-Python port of the IMM (Immersive Media) `.imm` binary exporter plus a
Blender 5.2 LTS add-on that records Blender scenes into the format.

* **Phase A — core library** (`imm/`): a Blender-independent writer, a
  decoder/validator, CLI tools and tests. No `bpy` code.
* **Phase B — Blender add-on**: an installable Blender 5.2 extension
  (`IMM Exporter`) that maps scene data (grease-pencil paint, pictures,
  sounds, spawn areas) onto `imm.document.Sequence` and writes `.imm` files,
  plus a deterministic example scene and a Blender-run integration test.

Reference implementations: `libImmExporter` (writer), `libImmImporter`
(authoritative decoder) and `libImmCore` compression primitives in the
`IMM` repository.

## Layout

```
imm/                     the library (imports only stdlib + numpy; never bpy)
  tick.py                piTick: integer ticks, allowed framerates, conversions
  trans3d.py             quatd / trans3d / flip3 / matrix conversions (piVecTypes port)
  compression.py         piQuantize, piPredictors, piTransforms::piNormal, piBitInterlacer
  stream.py              ByteWriter / ByteReader little-endian primitives
  document.py            Sequence, Layer + LayerPaint/Drawing/Element/Point,
                         LayerPicture, LayerSound, LayerSpawnArea
  export.py              toImmersive port: export_to_memory / export_to_file
  import_imm.py          fromImmersive port: inspect_bytes, read_bytes, read_file,
                         validate_bytes, decode_paint_drawing
blender_manifest.toml    Blender 5.2 extension manifest
__init__.py              add-on entry: operator bpy.ops.export_scene.imm + File>Export menu
blender_export.py        bpy -> imm.document.Sequence mapping + export_scene()
examples/
  make_test_scene.py     deterministic test scene builder + CLI self-test
tests/                   unittest suite (core + Blender integration test)
tools/
  imm_inspect.py         CLI inspector (--json, --paint, --limit N)
  imm_roundtrip.py       decode -> document -> re-export -> decode -> compare
  cpp_oracle.py          builds/runs oracle.cpp and compares against the Python port
  oracle/oracle.cpp      deterministic C++ test-vector generator
docs/
  BLENDER_MAPPING.md     reference tables: object->layer, custom properties, limits
```

## Blender add-on (Phase B)

### Install (Blender 5.2 LTS)

Build and install the extension zip (Blender's extension CLI):

```sh
blender --command extension build --source-dir /path/to/imm_export_blender \
        --output-filepath dist/imm_export_blender.zip
blender --command extension validate dist/imm_export_blender.zip
blender --command extension install-file -r user_default -e dist/imm_export_blender.zip
```

The add-on installs under
`~/.config/blender/5.2/extensions/user_default/imm_export_blender/` and
imports as `bl_ext.user_default.imm_export_blender`.

For development you can also drop (or symlink) the repository into Blender's
scripts directory, or keep the repo anywhere and run tests headless (below).

### Usage

* `File > Export > IMM (.imm)` or `bpy.ops.export_scene.imm(filepath=...)`.
* Operator options: *Selected Objects Only*, *Bake Animation* (sample animated
  transforms into per-frame keys; on by default), *Audio Codec*
  (Auto / Opus / Ogg / WAV).
* Mapping summary:

| Blender | IMM |
|---|---|
| EMPTY | Group (or Picture with `imm_image`) |
| GREASEPENCIL | Group + one Paint layer per GP layer (strokes, vertex colors, radius) |
| MESH with `imm_picture` | Picture (mesh geometry ignored) |
| SPEAKER | Sound (OPUS/OGG via ffmpeg, WAV verbatim) |
| CAMERA | SpawnArea (initial spawn selection, default spawn synthesized) |
| animation | baked Transform keys (ticks, LINEAR) |

Details, custom properties, coordinate conversion and limits:
[`docs/BLENDER_MAPPING.md`](docs/BLENDER_MAPPING.md).

### Example scene (headless self-test)

```sh
blender -b --factory-startup --python-exit-code 1 \
    --python examples/make_test_scene.py -- --imm /tmp/out.imm
# optional: --workdir DIR, --blend PATH
```

Builds a deterministic scene (animated grease-pencil, picture, speaker,
camera spawn area, parent/child empties), exports it, validates the output
with the Phase A reader and prints a JSON summary + `TEST_OK`.

## Core library quick start (Phase A)

```python
import imm

seq = imm.Sequence(background_color=(0.05, 0.05, 0.05), frame_rate=24)
paint = seq.create_layer(seq.root, imm.LayerType.PAINT, "MyPaint")
drawing = imm.Drawing()
drawing.elements.append(
    imm.Element([imm.Point((x, 0.5, 0.0), (0, 1, 0), (0, 0, -1),
                           (1.0, 0.4, 0.2), 1.0, 0.02)
                 for x in (0.0, 0.25, 0.5, 1.0)],
                brush=imm.BrushSectionType.SEGMENT,
                visible=imm.VisibilityType.ALWAYS))
paint.impl.add_drawing(drawing)
paint.impl.add_frame(0)
paint.add_key(0, imm.AnimProperty.VISIBILITY, True)  # writer expects this key

spawn = seq.create_layer(seq.root, imm.LayerType.SPAWNAREA, "Spawn")
seq.set_initial_spawn_area(spawn)

imm.export_to_file(seq, "out.imm")
# or: data = imm.export_to_memory(seq)

seq2 = imm.read_file("out.imm")          # full decode incl. paint
problems = imm.validate_bytes(open("out.imm", "rb").read())  # [] == valid
info = imm.inspect_bytes(open("out.imm", "rb").read())       # structural dump
```

Layer ids are assigned at creation in pre-order (root first, then every
`create_layer` call); the exporter writes those ids into `Restable` and
backpatches each layer's inline `assetID` (index into the delayed asset
list, appended in pre-order). Groups write `0xffffffff`.

The importer reconstructs ids the same way (creation order), adds the
default `Visibility=true` key at t=0 when a layer has none (matching
`fiLayer::ReadTimeline`) and merges legacy `Position`/`Rotation`/`Scale`
timeline properties into `Transform` keys for timeline versions < 2.

## CLI tools

```sh
python3 tools/imm_inspect.py FILE [--json] [--paint] [--limit N]
#   chunk table, asset table, layer tree with key counts, paint stats
#   (--paint decodes drawings for bounding boxes); exits non-zero when
#   validation reports problems.

python3 tools/imm_roundtrip.py FILE [--out PATH]
#   decodes, re-exports, re-decodes and compares: structure, timelines,
#   transforms, paint points (quantization tolerances), raw asset blobs.
#   Exits non-zero on any failure.

python3 tools/cpp_oracle.py
#   compiles tools/oracle/oracle.cpp against the C++ compression core and
#   compares quantize/predictors/polar/interlace/trans3d vectors with the
#   Python port (skipped with exit 0 if g++ or the IMM sources are absent).
```

## Tests

```sh
# core (no Blender needed)
python3 -m unittest discover -s tests -v

# Blender integration test (Blender 5.2+)
blender -b --factory-startup --python-exit-code 1 \
    --python tests/test_blender_export.py

# example scene self-test (also exercises the exporter end-to-end)
blender -b --factory-startup --python-exit-code 1 \
    --python examples/make_test_scene.py -- --imm /tmp/out.imm
```

`tests/test_roundtrip_sample.py` needs
`~/GitHub/IMM/exampleImmFiles/sample1.imm` (override with `IMM_SAMPLE`).
`tests/test_blender_export.py` skips automatically under plain CPython
(no `bpy`) and covers: operator registration, export + `validate_bytes`,
tree/category expectations, paint decoding, asset bytes, baked transform
keys, the no-camera default spawn area, a rejected framerate and the
extension manifest.

## Blender-side notes / limitations

* Meshes are not exported: IMM's libImmExporter only has a Model3d stub, so a
  mesh must set `imm_picture` to become a picture (geometry is ignored).
* Grease-pencil materials are flattened to per-point vertex color; strokes
  drawn without vertex-color data fall back to white.
* Picture local geometry is a fixed quad (x ∈ [-ar, ar], y ∈ [-1, 1]); scale
  the object to size it. The empty-image datablock is not accessible through
  the 5.2 Python API, so pictures require the `imm_image` custom property.
  Images referenced only by `imm_image` should be packed or have a fake user
  (`use_fake_user`) so they persist in saved .blend files.
* Audio: OPUS/OGG require `ffmpeg` (+ `ffprobe` for channel counts); WAV
  embeds verbatim without ffmpeg. >2-channel (ambisonic) audio passes
  through with its channel count as-is (libopusenc family mapping caveat).
* No nested timelines / `Action` keys / `KeepAlive`; non-uniform object scale
  is approximated by a uniform scale (`trans3d.from_matrix`).
* Requires `fps_base == 1.0` and framerates dividing 12600 (24, 25, 30, 60, …).

## Format notes / deviations from the C++

* Chunk framing: `[8 ASCII signature][u64 payloadSize][payload]`, all
  little-endian; strings are `u32 byteLen` + UTF-8; `trans3d` is 65 bytes
  (quatd 4×f64, f64 scale, vec3d, u8 flip).
* Paint streams: 16 streams in fixed order, each `u32 compressedLen` +
  zlib data (level 9). Interlace bit counts differ from the descriptor
  bytes on purpose (posDC/pos 16, nor/dir/col 11, alp 9) — replicating the
  C++ exporter/reader. Stream 3 (box corners) is raw f32, zlib only.
* Paint DC streams: the per-element DC values are delta-coded across
  elements with a fresh predictor per drawing (first element stores the
  raw quantized value); delta predictors are reset with the first point's
  value of each element. This matches both the checked-in C++ and
  sample1.imm (verified empirically).
* `Model`/`Effect`/`Reference`/`Instance` layers raise
  `NotImplementedError` on export (the C++ Model serializer also fails).
* Spawn-area assets without a thumbnail get a minimal 16×16 black PNG
  (the C++ writes a 512×512 black JPEG).
* sample1.imm quirks tolerated by the reader (and reported by no
  validator check): its picture asset's blob length field overruns the
  asset bounds by 8 bytes (reads are clamped to the restable bounds), and
  its `Restable` layerIDs don't correspond to pre-order layer ids (one
  row even references an id one past the layer count). The C++ reader
  never uses the row's layerID, so mismatches are not flagged.
* Phase A stores picture/sound/thumbnail bytes verbatim (no re-encoding);
  the add-on picks PNG/JPG images and OPUS/OGG/WAV audio appropriately.
* `Performa` is optional when reading (sample1.imm predates it).

## Known risks

* Re-encoding decoded paint re-derives bounding boxes from quantized
  points; 1-LSB float drift can, in rare cases, change the point-dedup
  outcome (element/point counts). The roundtrip tool fails loudly if
  that happens (none observed on sample1.imm).
* The exporter encodes in double precision; the C++ uses float32, so
  byte-identical output is not guaranteed (values agree to within the
  quantization step; the roundtrip tolerances absorb this).
* Blender-side code (add-on, examples, integration test) is verified against
  Blender 5.2.5 LTS by the project's test harness, not necessarily on every
  dev machine; the pod's Blender version is authoritative.
