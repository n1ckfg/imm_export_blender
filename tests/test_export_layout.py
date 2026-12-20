import os
import struct
import tempfile
import unittest
import zlib

import imm
from imm import (AnimProperty, AssetFormat, BrushSectionType, Drawing, Element,
                 Interpolation, LayerType, PictureType, Point, Sequence,
                 SequenceType, SoundModifier, SpatialType, SpawnTracking,
                 VisibilityType, export_to_file, export_to_memory,
                 inspect_bytes, read_bytes, validate_bytes)
from imm.document import AttenuationType, ModifierType
from imm.trans3d import Trans3d


def make_point(i, n=3, wid=0.02, tra=1.0):
    x = i / max(1, n - 1)
    return Point((x, 0.5 * x, 0.25 * x), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0),
                 (0.8, 0.4, 0.2), tra, wid)


def make_element(n=4, visible=VisibilityType.ALWAYS, wid=0.02):
    pts = [make_point(i, n, wid) for i in range(n)]
    return Element(pts, BrushSectionType.SEGMENT, visible)


def chunks(data):
    out = []
    pos = 0
    while pos < len(data):
        sig = data[pos:pos + 8]
        size = struct.unpack_from("<Q", data, pos + 8)[0]
        out.append((sig, pos, size))
        pos += 16 + size
    return out


def top_level(seq, spawn=None):
    seq.create_layer(seq.root, LayerType.PAINT, "P1")
    la = seq.get_layer(1)
    la.impl.add_drawing(Drawing([make_element()]))
    la.impl.add_frame(0)
    seq.get_layer(0).add_key(0, AnimProperty.VISIBILITY, True)
    return seq


class TestBasicLayout(unittest.TestCase):
    def build(self):
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P1")
        p.impl.add_drawing(Drawing([make_element(4)]))
        p.impl.add_frame(0)
        seq.root.add_key(0, AnimProperty.VISIBILITY, True)
        return seq

    def test_top_level_framing(self):
        seq = self.build()
        data = export_to_memory(seq)
        cs = chunks(data)
        sigs = [c[0] for c in cs]
        self.assertEqual(sigs, [b"Immersiv", b"Category", b"CoordSys", b"Performa",
                                b"Sequence", b"Restable", b"Resource"])
        # sizes are exact payload lengths
        self.assertEqual(cs[0][2], 4)
        self.assertEqual(struct.unpack_from("<I", data, 16)[0], 0x00010001)
        self.assertEqual(cs[1][2], 4)
        self.assertEqual(cs[2][2], 2)
        self.assertEqual(cs[3][2], 32)
        self.assertEqual(data[cs[4][1]:cs[4][1] + 8], b"Sequence")
        # chunk sizes equal payload lengths: next chunk starts right after
        for i, (sig, off, size) in enumerate(cs[:-1]):
            self.assertEqual(cs[i + 1][1], off + 16 + size)
        # file ends exactly at the last chunk
        self.assertEqual(cs[-1][1] + 16 + cs[-1][2], len(data))
        # no trailing bytes
        self.assertEqual(validate_bytes(data), [])

    def test_category_payload(self):
        seq = self.build()
        data = export_to_memory(seq)
        off = chunks(data)[1][1]
        payload = data[off + 16:off + 16 + 4]
        # 1 drawing, 1 vis key -> still (0); no sound -> caps 0
        self.assertEqual(payload, bytes([0, 0, 0, 0]))

        seq2 = self.build()
        s = seq2.create_layer(seq2.root, LayerType.SOUND, "S")
        s.impl.audio_bytes = b"X"
        s.impl.asset_format = AssetFormat.WAV
        data2 = export_to_memory(seq2)
        off = chunks(data2)[1][1]
        self.assertEqual(data2[off + 16], 0)     # still
        self.assertEqual(data2[off + 17], 2)     # hasSound

        seq3 = self.build()
        p = seq3.get_layer(1)
        p.add_key(0, AnimProperty.TRANSFORM, Trans3d.identity())
        p.add_key(12600, AnimProperty.TRANSFORM, Trans3d.identity())
        data3 = export_to_memory(seq3)
        off = chunks(data3)[1][1]
        self.assertEqual(data3[off + 16], 1)     # animated

        seq4 = self.build()
        seq4.root.add_key(0, AnimProperty.ACTION, 1)
        data4 = export_to_memory(seq4)
        off = chunks(data4)[1][1]
        self.assertEqual(data4[off + 16], 2)     # comic

    def test_coordsys_performa(self):
        seq = self.build()
        data = export_to_memory(seq)
        cs = chunks(data)
        co = cs[2][1]
        self.assertEqual(data[co + 16:co + 18], b"\x00\x00")
        pe = cs[3][1]
        reqs = struct.unpack_from("<4Q", data, pe + 16)
        self.assertEqual(reqs, (0, 0, 0, 0))

    def test_sequence_payload(self):
        seq = self.build()
        sa = seq.create_layer(seq.root, LayerType.SPAWNAREA, "Spawn")
        sa.impl.version = 2
        seq.set_initial_spawn_area(sa)
        data = export_to_memory(seq)
        cs = chunks(data)
        seq_off = cs[4][1]
        r = imm.ByteReader(data, seq_off + 16, seq_off + 16 + cs[4][2])
        self.assertEqual(r.read_string(), "Root/Spawn")
        bg = r.read_float_array(3)
        self.assertEqual(bg, (0.0, 0.0, 0.0))
        # then a Layerdes chunk follows
        self.assertEqual(r.read_bytes(8), b"Layerdes")

    def test_restable_formula(self):
        seq = self.build()
        data = export_to_memory(seq)
        cs = chunks(data)
        self.assertEqual(cs[5][2], 4 + 20 * 1)  # one asset (paint)
        r = imm.ByteReader(data, cs[5][1] + 16, cs[5][1] + 16 + cs[5][2])
        self.assertEqual(r.read_uint32(), 1)
        layer_id, offset, size = r.read_uint32(), r.read_uint64(), r.read_uint64()
        self.assertEqual(layer_id, 1)  # root is 0, paint layer is 1
        res = chunks(data)[6]
        self.assertGreaterEqual(offset, res[1] + 16)
        self.assertLessEqual(offset + size, res[1] + 16 + res[2])

    def test_empty_asset_tables(self):
        seq = Sequence()
        data = export_to_memory(seq)
        cs = chunks(data)
        self.assertEqual(cs[5][2], 4)
        self.assertEqual(cs[6][2], 0)
        self.assertEqual(validate_bytes(data), [])
        back = read_bytes(data)
        self.assertEqual(back.get_num_layers(), 1)

    def test_model_layer_raises(self):
        seq = Sequence()
        seq.create_layer(seq.root, LayerType.MODEL, "M")
        with self.assertRaises(NotImplementedError):
            export_to_memory(seq)


class TestLayerdes(unittest.TestCase):
    def build_full(self):
        seq = Sequence(background_color=(0.1, 0.2, 0.3), frame_rate=30)
        g = seq.create_layer(seq.root, LayerType.GROUP, "G",
                             transform=Trans3d.translate((1.0, 2.0, 3.0)))
        p = seq.create_layer(g, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([make_element(5)]))
        p.impl.add_frame(0)
        pic = seq.create_layer(g, LayerType.PICTURE, "Pic")
        pic.impl.image_bytes = b"\xff\xd8FAKEJPEG"
        pic.impl.asset_format = AssetFormat.JPG
        snd = seq.create_layer(g, LayerType.SOUND, "Snd")
        snd.impl.audio_bytes = b"OGGDATAX"
        snd.impl.asset_format = AssetFormat.OGG
        sp = seq.create_layer(g, LayerType.SPAWNAREA, "Spawn")
        sp.impl.volume_type = 0
        seq.set_initial_spawn_area(sp)
        # timeline keys
        p.add_key(0, AnimProperty.VISIBILITY, True)
        p.add_key(525, AnimProperty.VISIBILITY, False)
        p.add_key(0, AnimProperty.OPACITY, 0.5)
        p.add_key(0, AnimProperty.TRANSFORM, Trans3d.translate((4.0, 0.0, 0.0)))
        p.add_key(1050, AnimProperty.TRANSFORM, Trans3d.translate((5.0, 0.0, 0.0)))
        return seq

    def test_layerdes_size_includes_children(self):
        data = export_to_memory(self.build_full())
        info = inspect_bytes(data)
        self.assertEqual(validate_bytes(data), [])
        # walk raw layerdes sizes: root layerdes must cover the whole subtree
        cs = chunks(data)
        seq_off = cs[4][1]
        r = imm.ByteReader(data, seq_off + 16, seq_off + 16 + cs[4][2])
        r.read_string()
        r.read_float_array(3)
        off = r.tell()
        sig = r.read_bytes(8)
        self.assertEqual(sig, b"Layerdes")
        size = r.read_uint64()
        self.assertEqual(off + 16 + size, cs[5][1])  # ends at Restable

    def test_timeline_v2_structure(self):
        data = export_to_memory(self.build_full())
        cs = chunks(data)
        seq_off = cs[4][1]
        r = imm.ByteReader(data, seq_off + 16, seq_off + 16 + cs[4][2])
        r.read_string()
        r.read_float_array(3)

        def skip_header(rd):
            rd.read_bytes(8)  # Layerdes sig
            rd.read_uint64()  # size
            rd.read_uint32()  # version
            rd.read_bytes(65 * 2)  # transform + pivot
            rd.read_bytes(4 + 1 + 8 + 4)  # opacity, isTimeline, duration, maxRepeat
            name = rd.read_string()
            rd.read_string()  # type name
            rd.read_uint32()  # assetID
            return name

        def read_timeline(rd):
            self.assertEqual(rd.read_bytes(8), b"Timeline")
            tsize = rd.read_uint64()
            tr = imm.ByteReader(data, rd.tell(), rd.tell() + tsize)
            self.assertEqual(tr.read_uint32(), 2)
            ids = []
            for _ in range(10):
                pid = tr.read_uint16()
                nk = tr.read_uint64()
                ids.append((pid, nk))
                for _ in range(nk):
                    tr.read_uint64()
                    tr.read_uint8()
                    if pid in (2, 3, 4):
                        tr.read_bytes(8 * (3 if pid == 2 else 4 if pid == 3 else 1))
                    elif pid == 9:
                        tr.read_bytes(65)
                    elif pid in (0, 7):
                        tr.read_uint8()
                    elif pid in (6, 8):
                        tr.read_uint32()
                    elif pid == 5:
                        tr.read_bytes(8)
                    elif pid == 1:
                        tr.read_bytes(4)
            rd.seek(rd.tell() + tsize)
            return ids

        # root: group with one child (G), which has 4 children; P is G's first
        name = skip_header(r)
        self.assertEqual(name, "Root")
        self.assertEqual(read_timeline(r), [(i, 0) for i in range(10)])
        self.assertEqual(r.read_uint32(), 1)  # root has 1 child
        name = skip_header(r)
        self.assertEqual(name, "G")
        self.assertEqual(read_timeline(r), [(i, 0) for i in range(10)])
        self.assertEqual(r.read_uint32(), 4)  # G has 4 children
        name = skip_header(r)
        self.assertEqual(name, "P")
        ids = read_timeline(r)
        self.assertEqual([p for p, _ in ids], list(range(10)))
        # obsolete properties carry zero keys
        for pid, nk in ids:
            if pid in (2, 3, 4):
                self.assertEqual(nk, 0)
        self.assertEqual(dict(ids)[0], 2)  # visibility 2 keys
        self.assertEqual(dict(ids)[9], 2)  # transform 2 keys

    def test_roundtrip_values(self):
        seq = self.build_full()
        data = export_to_memory(seq)
        back = read_bytes(data)
        self.assertEqual(back.get_num_layers(), 6)
        root, g, p, pic, snd, sp = back.all_layers()
        self.assertEqual(root.name, "Root")
        self.assertEqual(g.name, "G")
        self.assertEqual(g.parent, root)
        self.assertEqual(p.parent, g)
        self.assertEqual(back.get_info()[0], SequenceType.ANIMATED)
        self.assertAlmostEqual(back.background_color[0], 0.1, delta=1e-6)
        self.assertAlmostEqual(back.background_color[2], 0.3, delta=1e-6)
        self.assertEqual(seq.initial_spawn_area.full_name(),
                         back.initial_spawn_area.full_name())
        # transforms
        self.assertEqual(g.transform.translation, (1.0, 2.0, 3.0))
        # timeline
        vis = p.keys[AnimProperty.VISIBILITY]
        self.assertEqual([k.time for k in vis], [0, 525])
        self.assertEqual([k.value for k in vis], [True, False])
        self.assertAlmostEqual(p.keys[AnimProperty.OPACITY][0].value, 0.5, delta=1e-7)
        tr = p.keys[AnimProperty.TRANSFORM]
        self.assertEqual([k.time for k in tr], [0, 1050])
        self.assertEqual(tr[0].value.translation, (4.0, 0.0, 0.0))
        self.assertEqual(tr[1].value.translation, (5.0, 0.0, 0.0))
        # assets decoded
        self.assertEqual(len(p.impl.drawings), 1)
        self.assertEqual(len(p.impl.drawings[0].elements[0].points), 5)
        self.assertEqual(pic.impl.image_bytes, b"\xff\xd8FAKEJPEG")
        self.assertEqual(snd.impl.audio_bytes, b"OGGDATAX")
        self.assertEqual(int(snd.impl.asset_format), 4)
        self.assertEqual(sp.impl.volume_type, 0)

    def test_ids_preorder(self):
        data = export_to_memory(self.build_full())
        back = read_bytes(data)
        ids = [la.id for la in back.all_layers()]
        self.assertEqual(ids, [0, 1, 2, 3, 4, 5])


class TestPaint(unittest.TestCase):
    def test_empty_drawing(self):
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([]))
        p.impl.add_frame(0)
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        info = inspect_bytes(data)
        asset = info["assets"][0]
        self.assertEqual(asset["drawings"][0]["num_elements"], 0)
        back = read_bytes(data)
        self.assertEqual(len(back.get_layer(1).impl.drawings), 1)
        self.assertEqual(len(back.get_layer(1).impl.drawings[0].elements), 0)

    def test_multiple_drawings_frames(self):
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([make_element(4)]))
        p.impl.add_drawing(Drawing([make_element(6)]))
        p.impl.add_frame(0)
        p.impl.add_frame(1)
        p.impl.add_frame(1)
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        info = inspect_bytes(data)
        asset = info["assets"][0]
        self.assertEqual(asset["frames"], [0, 1, 1])
        self.assertEqual([d["tot_points"] for d in asset["drawings"]], [4, 6])
        back = read_bytes(data)
        ip = back.get_layer(1).impl
        self.assertEqual(ip.frame_to_drawing, [0, 1, 1])
        self.assertEqual([len(d.elements[0].points) for d in ip.drawings], [4, 6])

    def test_always_vs_fade_dir_streams(self):
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([make_element(4, VisibilityType.ALWAYS)]))
        p.impl.add_frame(0)
        data = export_to_memory(seq)
        info = inspect_bytes(data)
        sb = info["assets"][0]["drawings"][0]["stream_bytes"]
        # streams 6 (dirDC) and 12 (dir) must be zero for Always elements
        self.assertEqual(sb[6], 0)
        self.assertEqual(sb[12], 0)

        seq2 = Sequence()
        p2 = seq2.create_layer(seq2.root, LayerType.PAINT, "P")
        p2.impl.add_drawing(Drawing([make_element(4, VisibilityType.FADE_POW2)]))
        p2.impl.add_frame(0)
        data2 = export_to_memory(seq2)
        info2 = inspect_bytes(data2)
        sb2 = info2["assets"][0]["drawings"][0]["stream_bytes"]
        self.assertNotEqual(sb2[6], 0)
        self.assertNotEqual(sb2[12], 0)
        self.assertEqual(validate_bytes(data2), [])
        # decoded dir is a sane unit-ish vector
        el = read_bytes(data2).get_layer(1).impl.drawings[0].elements[0]
        d = el.points[0].dir
        self.assertAlmostEqual(sum(c * c for c in d), 1.0, delta=1e-5)

    def test_paint_header(self):
        seq = Sequence(frame_rate=25)
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([make_element(4)]))
        p.impl.add_frame(0)
        data = export_to_memory(seq)
        # inline paint data: version(4) fpsNum(2) fpsDen(2) maxRepeat(4)
        # numDrawings(4) numFrames(4)
        info = inspect_bytes(data)
        inline = [lr["inline"] for lr in info["layers"]
                  if lr["type_name"] == "Quill.Paint"][0]
        self.assertEqual(inline["version"], 1)
        self.assertEqual(inline["fps"], 25)
        self.assertEqual(inline["num_drawings"], 1)
        self.assertEqual(inline["num_frames"], 1)

    def test_dedup_and_bbox(self):
        # two identical points in the middle get deduplicated
        pts = [make_point(0, 4), make_point(1, 4), make_point(1, 4), make_point(3, 4)]
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([Element(pts, BrushSectionType.SEGMENT)]))
        p.impl.add_frame(0)
        data = export_to_memory(seq)
        back = read_bytes(data)
        el = back.get_layer(1).impl.drawings[0].elements[0]
        self.assertEqual(len(el.points), 3)  # first, one dup dropped, last kept
        self.assertEqual(validate_bytes(data), [])

    def test_bogus_element_raises(self):
        # width beyond 1.7*biggest must be clamped, not crash
        pts = [make_point(0, 2, wid=100.0), make_point(1, 2, wid=100.0)]
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([Element(pts, BrushSectionType.SEGMENT)]))
        p.impl.add_frame(0)
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        back = read_bytes(data)
        el = back.get_layer(1).impl.drawings[0].elements[0]
        self.assertEqual(len(el.points), 2)


class TestPictureSoundSpawn(unittest.TestCase):
    def test_picture(self):
        seq = Sequence()
        pic = seq.create_layer(seq.root, LayerType.PICTURE, "Pic")
        pic.impl.image_bytes = b"PNGDATA"
        pic.impl.asset_format = AssetFormat.PNG
        pic.impl.picture_type = PictureType.IMAGE_360_EQUIRECT_MONO
        pic.impl.is_viewer_locked = True
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        back = read_bytes(data)
        ip = back.get_layer(1).impl
        self.assertEqual(ip.image_bytes, b"PNGDATA")
        self.assertEqual(int(ip.asset_format), 1)
        self.assertEqual(int(ip.picture_type), 1)
        self.assertTrue(ip.is_viewer_locked)
        # raw layout: u32 format + u64 len + bytes
        info = inspect_bytes(data)
        a = info["assets"][0]
        raw = data[a["offset"]:a["offset"] + a["size"]]
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0], 1)
        self.assertEqual(struct.unpack_from("<Q", raw, 4)[0], 7)
        self.assertEqual(raw[12:], b"PNGDATA")

    def test_sound_wav_ogg_opus(self):
        for fmt, blob, extra in ((3, b"WAVDATA", b""), (4, b"OGGDATA", b""),
                                 (5, b"OPUSDATA", struct.pack("<I", 2))):
            seq = Sequence()
            snd = seq.create_layer(seq.root, LayerType.SOUND, "S")
            snd.impl.asset_format = AssetFormat(fmt)
            snd.impl.audio_bytes = blob
            snd.impl.num_channels = 2
            snd.impl.spatial_type = SpatialType.POSITIONAL
            snd.impl.is_looping = True
            snd.impl.gain = 0.75
            snd.impl.attenuation = (AttenuationType.LOGARITHMIC, 0.3, 4.0)
            snd.impl.modifier = SoundModifier()
            data = export_to_memory(seq)
            self.assertEqual(validate_bytes(data), [])
            raw = data[chunks(data)[6][1] + 16:]
            self.assertEqual(struct.unpack_from("<I", raw, 0)[0], fmt)
            if fmt == 5:
                self.assertEqual(raw[4:8], struct.pack("<I", 2))
            back = read_bytes(data)
            ip = back.get_layer(1).impl
            self.assertEqual(ip.audio_bytes, blob)
            self.assertEqual(int(ip.asset_format), fmt)
            self.assertEqual(int(ip.spatial_type), 2)
            self.assertTrue(ip.is_looping)
            self.assertAlmostEqual(ip.gain, 0.75, delta=1e-6)
            self.assertEqual(int(ip.attenuation[0]), 2)
            self.assertAlmostEqual(ip.attenuation[1], 0.3, delta=1e-6)
            self.assertAlmostEqual(ip.attenuation[2], 4.0, delta=1e-6)

    def test_sound_modifier_variants(self):
        # cone
        seq = Sequence()
        snd = seq.create_layer(seq.root, LayerType.SOUND, "S")
        snd.impl.audio_bytes = b"X"
        snd.impl.asset_format = AssetFormat.WAV
        snd.impl.modifier = SoundModifier(ModifierType.DIRECTIONAL_CONE,
                                          cone=(0.5, 0.2, 0.1))
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        back = read_bytes(data)
        m = back.get_layer(1).impl.modifier
        self.assertEqual(int(m.type), 1)
        self.assertAlmostEqual(m.cone[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(m.cone[2], 0.1, delta=1e-6)
        # frustum
        seq2 = Sequence()
        snd2 = seq2.create_layer(seq2.root, LayerType.SOUND, "S")
        snd2.impl.audio_bytes = b"X"
        snd2.impl.asset_format = AssetFormat.WAV
        snd2.impl.modifier = SoundModifier(ModifierType.DIRECTIONAL_FRUS,
                                           frus=(0.4, 0.3, 0.2, 0.1))
        data2 = export_to_memory(seq2)
        self.assertEqual(validate_bytes(data2), [])
        back2 = read_bytes(data2)
        m2 = back2.get_layer(1).impl.modifier
        self.assertEqual(int(m2.type), 2)
        self.assertAlmostEqual(m2.frus[3], 0.1, delta=1e-6)

    def test_spawn_sphere_box_fallback(self):
        # sphere with thumbnail
        seq = Sequence()
        sp = seq.create_layer(seq.root, LayerType.SPAWNAREA, "Spawn")
        sp.impl.volume_type = 0
        sp.impl.sphere = (0.0, 1.0, 0.0, 2.5)
        sp.impl.thumbnail_format = AssetFormat.JPG
        sp.impl.thumbnail_bytes = b"JPGTHUMB"
        sp.impl.tracking = SpawnTracking.FLOOR
        sp.impl.translate = (True, False, True)
        data = export_to_memory(seq)
        self.assertEqual(validate_bytes(data), [])
        back = read_bytes(data)
        isp = back.get_layer(1).impl
        self.assertEqual(isp.thumbnail_bytes, b"JPGTHUMB")
        self.assertEqual(int(isp.thumbnail_format), 2)
        self.assertEqual(isp.volume_type, 0)
        self.assertEqual(isp.tracking, SpawnTracking.FLOOR)
        self.assertEqual(isp.translate, (True, False, True))
        # box without thumbnail -> fallback PNG
        seq2 = Sequence()
        sp2 = seq2.create_layer(seq2.root, LayerType.SPAWNAREA, "Spawn2")
        sp2.impl.volume_type = 1
        sp2.impl.box = (-1.0, 1.0, 0.0, 2.0, -1.0, 1.0)
        data2 = export_to_memory(seq2)
        self.assertEqual(validate_bytes(data2), [])
        raw = data2[chunks(data2)[6][1] + 16:]
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0], 1)  # PNG
        blen = struct.unpack_from("<Q", raw, 4)[0]
        self.assertEqual(raw[12:16], b"\x89PNG")
        self.assertEqual(len(raw), 12 + blen)
        back2 = read_bytes(data2)
        isp2 = back2.get_layer(1).impl
        self.assertEqual(isp2.volume_type, 1)
        self.assertEqual(isp2.box, (-1.0, 1.0, 0.0, 2.0, -1.0, 1.0))
        # the original document had no thumbnail; the exporter wrote the
        # fallback PNG, so the re-decoded layer carries it
        self.assertIsNone(sp2.impl.thumbnail_bytes)
        self.assertIsNotNone(isp2.thumbnail_bytes)
        self.assertTrue(isp2.thumbnail_bytes.startswith(b"\x89PNG"))
        # inline hasScreenshot flag reflects provided thumbnail
        info = inspect_bytes(data2)
        inline = [lr["inline"] for lr in info["layers"]
                  if lr["type_name"] == "Quill.SpawnArea"][0]
        self.assertFalse(inline["has_screenshot"])
        info1 = inspect_bytes(data)
        inline1 = [lr["inline"] for lr in info1["layers"]
                   if lr["type_name"] == "Quill.SpawnArea"][0]
        self.assertTrue(inline1["has_screenshot"])


class TestExportFile(unittest.TestCase):
    def test_export_to_file(self):
        seq = Sequence()
        p = seq.create_layer(seq.root, LayerType.PAINT, "P")
        p.impl.add_drawing(Drawing([make_element(4)]))
        p.impl.add_frame(0)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "out.imm")
            export_to_file(seq, path)
            with open(path, "rb") as f:
                data = f.read()
        self.assertEqual(data, export_to_memory(seq))


if __name__ == "__main__":
    unittest.main()
