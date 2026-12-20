# imm_export_blender Architecture

A pure-Python port of the IMM (Immersive Media) `.imm` binary writer/reader and a Blender 5.2 LTS add-on (`IMM Exporter`) that records Blender scenes as `.imm` files. Phase A (`imm/`) is a Blender-independent core built on the standard library plus `numpy`; Phase B (the add-on) only translates a live `bpy` scene into the core's `imm.document.Sequence` model. The central design idea is a strict split: all format logic (document model, binary chunks, compression, decoding) lives in `imm/` and never imports `bpy`, while `blender_export.py` does nothing but map Blender datablocks into that model and hand it to `imm.export.export_to_file`.

## 1. Overview

The system implements two directions of a custom binary format whose reference implementations are the C++ `libImmExporter`, `libImmImporter` and `libImmCore` in the external `IMM` repository. On export, Blender objects are classified and mapped onto a layer tree (`Group`, `Paint`, `Picture`, `Sound`, `SpawnArea`), serialized into chunked binary data, then decoded/validated by the Python reader. Quantized paint streams follow the C++ bit-interlacing and predictor scheme, with a C++ oracle comparison (`tools/oracle/oracle.cpp`) used to check the ported primitives.

## 2. Core Components

### Core library — package `imm/` (`imm/__init__.py`)

- `imm/document.py`: the document model (`Sequence`, `Layer`, `LayerPaint`/`Drawing`/`Element`/`Point`, `LayerPicture`, `LayerSound`, `LayerSpawnArea`, plus enums such as `LayerType`, `AnimProperty`, `Interpolation`). `Sequence.create_layer` assigns pre-order layer ids.
- `imm/tick.py`: `piTick` port — integer ticks at `TICKS_PER_SECOND = 12600` and `is_framerate_allowed` (framerates dividing 12600).
- `imm/trans3d.py`: `Quat`, `Trans3d`, `Flip3` and matrix conversions (`from_matrix`, `get_scale_average`) ported from `piVecTypes.h`.
- `imm/compression.py`: `piQuantize` scalar/vector helpers, predictors (`Size1Order1`, `Size2Order1`, `Size3Order1`, `Size3Order2`), polar/ipolar, and numpy-vectorized bit interlace/deinterlace.
- `imm/stream.py`: `ByteWriter` / `ByteReader` little-endian primitives with forward/back-patch and string/blob helpers.
- `imm/export.py`: `toImmersive` port; `export_to_memory` and `export_to_file` write the top-level chunks (`Immersiv`, `Category`, `CoordSys`, `Performa`, `Sequence`, `Restable`, `Resource`) and paint/picture/sound/spawn assets.
- `imm/import_imm.py`: `fromImmersive` port; `read_bytes`/`read_file` decode into `Sequence`, `inspect_bytes` returns a structural dump, `validate_bytes` returns a list of problems, `decode_paint_drawing` decodes one paint asset.

### Blender add-on (`__init__.py`, `blender_export.py`, `blender_manifest.toml`)

- `__init__.py`: registers `bpy.ops.export_scene.imm` with `selected_only`, `bake_animation` and `audio_codec` options and hooks `File > Export > IMM (.imm)`; imports the core relative (`from .imm import ...`) when installed and flat otherwise.
- `blender_export.py`: `build_sequence()` collects visible/selected objects, classifies them (`EMPTY`→Group/Picture, `GREASEPENCIL`→Group+Paint layers, `MESH` with `imm_picture`→Picture, `SPEAKER`→Sound, `CAMERA`→SpawnArea), evaluates the frame range, converts object transforms with the Z-up→Y-up matrix `_COORD_MATRIX`, samples animation into `Transform` keys, encodes audio through `ffmpeg`/`ffprobe`, and synthesizes a default spawn area when none is exported. `export_scene()` calls the core writer and returns a stats dict.
- `blender_manifest.toml`: Blender 5.2 extension manifest (`id = "imm_export_blender"`, version 0.1.0, GPL-3.0-or-later), excluding tests, tools, docs and examples from the build.
- Mapping tables and custom properties are documented separately in `docs/BLENDER_MAPPING.md`.

### CLI tools and C++ oracle (`tools/`)

- `tools/imm_inspect.py`: prints chunk/asset/layer-tree summaries (`--json`, `--paint`, `--limit`) and exits non-zero on validation problems.
- `tools/imm_roundtrip.py`: decode → rebuild document → re-export → re-decode and compare structure, timelines, transforms, paint points and asset blobs.
- `tools/cpp_oracle.py`: compiles `tools/oracle/oracle.cpp` (with `tools/oracle/compat.h`) against the external C++ sources in `~/GitHub/IMM/code` and compares vectors with `imm/compression.py` and `imm/trans3d.py`.

## 3. Data Flow

```mermaid
graph TD
    A[Blender scene via bpy] --> B[__init__.py operator export_scene.imm]
    B --> C[blender_export.py build_sequence]
    C --> D[imm.document.Sequence]
    D --> E[imm/export.py export_to_file]
    E --> F[.imm binary chunks]
    F --> G[imm/import_imm.py read/validate/inspect]
    G --> H[imm.document.Sequence or problem list]
    E -. assets .-> I[ffmpeg/ffprobe for OPUS/OGG, raw WAV]
    J[tools/imm_roundtrip.py & imm_inspect.py] --> G
```

Export collects objects from `context.view_layer.objects`, resolves the nearest exported ancestor for transforms, builds paint drawings by mapping scene frames to the latest grease-pencil frame (`_build_paint_impl`), flattens images/sounds into raw asset bytes, and emits layers in pre-order. `export_to_memory` writes delayed asset blobs and back-patches `Restable`/asset ids. On read, `import_imm.py` parses chunks, rebuilds the layer tree, adds the default `Visibility=true` key when missing, and merges legacy transform keys for timeline versions `< 2`.

## 4. Repository Layout

```
imm_export_blender/
├── __init__.py                  add-on entry: operator + export menu
├── blender_export.py            bpy -> imm.document.Sequence mapping
├── blender_manifest.toml        Blender 5.2 extension manifest
├── README.md                    usage, format notes, limitations
├── imm/                         Blender-independent core library
│   ├── __init__.py              public exports
│   ├── document.py              Sequence / Layer / typed impls
│   ├── export.py                .imm writer (toImmersive port)
│   ├── import_imm.py            reader, validator, inspector
│   ├── compression.py           quantize / predictors / interlace
│   ├── stream.py                little-endian byte streams
│   ├── tick.py                  piTick conversions
│   └── trans3d.py               quatd / trans3d / matrix math
├── docs/
│   └── BLENDER_MAPPING.md       object, property and limit tables
├── examples/
│   └── make_test_scene.py       deterministic scene builder + self-test
├── tests/                       unittest suite (core + Blender)
│   ├── test_blender_export.py
│   ├── test_compression.py
│   ├── test_cpp_oracle.py
│   ├── test_export_layout.py
│   ├── test_roundtrip_sample.py
│   ├── test_tick.py
│   └── test_trans3d.py
└── tools/
    ├── imm_inspect.py           CLI inspector
    ├── imm_roundtrip.py         re-export comparison tool
    ├── cpp_oracle.py            C++ vs Python vector comparison
    └── oracle/
        ├── compat.h
        └── oracle.cpp           deterministic C++ vector generator
```

## 5. Build / Run / Usage

Commands as documented in `README.md`:

```sh
# Build and install the Blender extension
blender --command extension build --source-dir /path/to/imm_export_blender \
        --output-filepath dist/imm_export_blender.zip
blender --command extension validate dist/imm_export_blender.zip
blender --command extension install-file -r user_default -e dist/imm_export_blender.zip

# Operator usage
File > Export > IMM (.imm)
bpy.ops.export_scene.imm(filepath=...)

# CLI tools
python3 tools/imm_inspect.py FILE [--json] [--paint] [--limit N]
python3 tools/imm_roundtrip.py FILE [--out PATH]
python3 tools/cpp_oracle.py

# Example scene self-test
blender -b --factory-startup --python-exit-code 1 \
    --python examples/make_test_scene.py -- --imm /tmp/out.imm
```

Core library use is via `imm.Sequence`, `create_layer`, and `imm.export_to_file` / `imm.export_to_memory`; reading uses `imm.read_file`, `imm.validate_bytes` and `imm.inspect_bytes` (example in `README.md`).

## 6. Constraints & Limitations

- `imm/` must not import `bpy`; Blender-specific code is confined to `__init__.py` and `blender_export.py` (plus tests and `examples/`).
- Meshes are not exported as geometry; a mesh needs `imm_picture` to become a picture. `Model`/`Effect`/`Reference`/`Instance` layers raise `NotImplementedError` on export.
- Requires `scene.render.fps_base == 1.0` and a framerate allowed by `imm.tick`; non-uniform scale is approximated by a uniform scale in `trans3d.from_matrix`.
- OPUS/OGG audio requires `ffmpeg` (`ffprobe` for channels); WAV is embedded verbatim. No nested timelines / `Action` keys / `KeepAlive`.
- Picture local geometry is a fixed quad; `imm_image` is required for image lookup in common cases (see `docs/BLENDER_MAPPING.md` and `README.md`).
- Byte-identical output to the C++ exporter is not guaranteed: the Python port encodes in double precision, and quantized paint re-encoding can shift point deduplication in rare cases.
- `tools/cpp_oracle.py` and `tests/test_cpp_oracle.py` skip when `g++` or the external `IMM` sources are absent; `tests/test_roundtrip_sample.py` requires the sample `.imm` or `IMM_SAMPLE`.
- The `dist/` directory is a build output excluded from the extension package per `blender_manifest.toml`.

## 7. Testing

- `tests/test_export_layout.py`: top-level chunk framing, asset/layer layout and validation.
- `tests/test_compression.py`, `tests/test_trans3d.py`, `tests/test_tick.py`: unit tests for the ported primitives.
- `tests/test_cpp_oracle.py`: invokes `tools/cpp_oracle.py` and tolerates a clean skip.
- `tests/test_roundtrip_sample.py`: optional sample-file roundtrip (path from `IMM_SAMPLE`).
- `tests/test_blender_export.py`: runs inside Blender (skipped under plain CPython) covering operator registration, export/validation, tree expectations, paint decoding, audio bytes, baked keys, default spawn area, framerate rejection and the manifest.

```sh
python3 -m unittest discover -s tests -v
blender -b --factory-startup --python-exit-code 1 \
    --python tests/test_blender_export.py
```
