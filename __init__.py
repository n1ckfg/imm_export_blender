"""IMM Exporter — Blender add-on entry point (Phase B).

Registers ``bpy.ops.export_scene.imm`` (File > Export > IMM (.imm)) which
records the scene into an ``imm.document.Sequence`` and writes a binary
``.imm`` container via the pure-Python ``imm`` core.

Works both as an installed Blender 5.2 extension (package
``bl_ext.user_default.imm_export_blender``) and with the repository root on
``sys.path`` (flat dev imports).
"""

import bpy
from bpy.props import (BoolProperty, EnumProperty, StringProperty)
from bpy_extras.io_utils import ExportHelper

try:  # installed extension / package context
    from . import blender_export
except ImportError:  # flat dev: repository root on sys.path
    import blender_export  # noqa: F401


class EXPORT_SCENE_OT_imm(bpy.types.Operator, ExportHelper):
    """Export the scene to an IMM (.imm) immersive media file"""

    bl_idname = "export_scene.imm"
    bl_label = "Export IMM (.imm)"
    filename_ext = ".imm"
    filter_glob: StringProperty(default="*.imm", options={'HIDDEN'})

    selected_only: BoolProperty(
        name="Selected Objects Only",
        description="Export only the selected (and visible) objects",
        default=False,
    )
    bake_animation: BoolProperty(
        name="Bake Animation",
        description="Sample animated object transforms into per-frame Transform keys",
        default=True,
    )
    audio_codec: EnumProperty(
        name="Audio Codec",
        description="Audio encoding for embedded Sound layers",
        items=[
            ('AUTO', 'Auto', 'Prefer OPUS, then OGG, then WAV'),
            ('OPUS', 'Opus (Ogg)', 'Ogg Opus via ffmpeg'),
            ('OGG', 'Ogg Vorbis', 'Ogg Vorbis via ffmpeg'),
            ('WAV', 'WAV', 'Embed WAV directly (no ffmpeg)'),
        ],
        default='AUTO',
    )

    def execute(self, context):
        try:
            stats = blender_export.export_scene(
                context, self.filepath,
                selected_only=self.selected_only,
                bake_animation=self.bake_animation,
                audio_codec=self.audio_codec)
        except blender_export.ExportError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        audio = stats.get("audio", {})
        self.report(
            {'INFO'},
            "Exported {} ({} bytes, {} frames @ {} fps; layers: {} group, {} paint, "
            "{} picture, {} sound, {} spawn area; audio: opus {}, ogg {}, wav {})"
            .format(stats.get("filepath", self.filepath), stats.get("bytes", 0),
                    stats.get("frames", 0), stats.get("fps", 0),
                    stats.get("layers", {}).get("Group", 0),
                    stats.get("layers", {}).get("Paint", 0),
                    stats.get("layers", {}).get("Picture", 0),
                    stats.get("layers", {}).get("Sound", 0),
                    stats.get("layers", {}).get("SpawnArea", 0),
                    audio.get("opus", 0), audio.get("ogg", 0), audio.get("wav", 0)))
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "selected_only")
        layout.prop(self, "bake_animation")
        layout.prop(self, "audio_codec")


def menu_func(self, context):
    self.layout.operator("export_scene.imm")


_CLASSES = (EXPORT_SCENE_OT_imm,)


def register():
    for cls in _CLASSES:
        try:
            bpy.utils.register_class(cls)
        except (ValueError, RuntimeError):
            pass  # already registered (double register guard)
    try:
        bpy.types.TOPBAR_MT_file_export.append(menu_func)
    except (ValueError, RuntimeError, AttributeError):
        pass


def unregister():
    try:
        bpy.types.TOPBAR_MT_file_export.remove(menu_func)
    except (ValueError, RuntimeError, AttributeError):
        pass
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except (ValueError, RuntimeError):
            pass


if __name__ == "__main__":
    register()
