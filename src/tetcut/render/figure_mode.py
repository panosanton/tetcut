"""Presentation styling for screenshots that go into a document.

The interactive defaults are tuned for looking at a simulation on a screen:
a dark grey background, one overhead light, a glossy mid-blue material, and
smooth shading with no edges drawn. Three of those choices work against a
printed figure.

1. THE BACKGROUND IS DARK. pyGandalf clears to 0.25 grey, which is #404040.
   On a white page a 16:9 block of #404040 is the largest and darkest thing
   on the sheet, and the subject sits inside it rather than on the page.

2. THE UNLIT SIDE GOES BLACK. The stock Blinn-Phong shader uses an ambient
   coefficient of 0.1, so with a single light of intensity 0.75 the ambient
   term is 0.075. Any face pointing away from the light is drawn at 7.5 per
   cent of the material colour, which is indistinguishable from black in
   print. With one overhead light that is the entire lower half of the
   subject.

3. THE TETRAHEDRA ARE INVISIBLE. The drawn surface is the boundary of the
   tetrahedral mesh, but it is shaded smoothly, so a reader sees a blob and
   has no evidence that the thing is volumetric at all.

This module fixes all three WITHOUT modifying pyGandalf and without a new
shader, because tetcut's contract is that the framework stays a stock
checkout. Items 1 and 2 are scene data: a clear colour, light positions and
intensities, and material constants, all of which pyGandalf already exposes.
Item 3 is one extra draw pass, which is a subclass of the rendering system.

WHY NOT A NEW SHADER. Raising the ambient coefficient directly would be the
obvious fix for item 2, but the coefficient is a constant inside the stock
fragment shader. Shipping a modified copy means the figures are rendered by a
different program from the one the thesis measures, which is a difference
worth avoiding for a cosmetic gain. A fill light reaches the same place using
the lighting rig the shader already implements.
"""
import glm

from OpenGL import GL as gl

from pyGandalf.renderer.opengl_renderer import OpenGLRenderer
from pyGandalf.systems.opengl_rendering_system import (
    OpenGLStaticMeshRenderingSystem)


# --------------------------------------------------------------------------
# Scene constants
# --------------------------------------------------------------------------

# Not pure white. A figure printed on white paper with a pure white
# background has no boundary, so a reader cannot tell where the render stops
# and the page begins, and any caption rule has to do that work instead. A
# very light grey is still "light background" by any reading and keeps the
# frame legible without a border rule.
BACKGROUND = glm.vec4(0.96, 0.96, 0.97, 1.0)

# Lighter and less saturated than the interactive 0.3/0.5/0.8. On a light
# background the eye compares the subject with the page rather than with a
# dark surround, so the interactive blue reads as near-black.
SURFACE_COLOR = glm.vec4(0.3, 0.5, 0.8, 1.0)

# The stock material uses 5.0, which with intensity 0.75 puts the specular
# term up to 3.75 and blows the highlight to white. On a light background a
# blown highlight is a hole in the subject. Matte is what a figure wants.
# Lower than it would need to be with one light, because five lights each
# contribute a specular lobe and they add.
GLOSSINESS = 0.15

# Key and fill. The key sits up and to the camera's right, the fill opposite
# and below at a third of the strength, which lifts the shadow side off black
# while keeping enough gradient to read the form. Their sum is 0.80, close to
# the single interactive light's 0.75, so the lit side is not brighter than
# before; what changes is the floor, not the ceiling.
# A five-light dome. THE SHADER'S AMBIENT TERM IS 0.1 TIMES THE SUM OF THE
# LIGHT INTENSITIES, which ties the shadow floor to the lit ceiling: making
# one light brighter to lift the shadows raises the lit side by ten times as
# much. More lights raise the sum, and so the floor, while any one face still
# receives diffuse only from the two or three it faces.
#
# The key is well off to the side rather than over the camera's shoulder. A
# key near the view direction lights every forward-facing part about equally,
# which is flat; sideways puts a terminator across the subject, which is what
# makes a curved surface read as curved.
#
# The back light exists for a different reason: on a light background a dark
# silhouette edge merges into the page along its own outline, and a little
# rim separation keeps the shape readable.
LIGHT_RIG = (
    (glm.vec3(7.0, 6.0, 3.0), 0.85),     # key, upper right, front
    (glm.vec3(-7.0, 2.0, 3.0), 0.30),    # fill, opposite side
    (glm.vec3(0.0, -5.0, 2.0), 0.25),    # from below, lifts the underside
    (glm.vec3(0.0, 2.0, 8.0), 0.30),     # from the camera, lifts what faces us
    (glm.vec3(2.0, 4.0, -7.0), 0.25),    # back, for rim separation
)

# Face categories. The outer surface keeps SURFACE; the wound, which is the
# surface the cut creates, takes the same warm tone the tetrahedral-structure
# figure uses for interior faces exposed by its cutaway. A reader who has seen
# that figure already knows what orange means here: material that was inside
# the solid until something opened it.
#
# The collar sits between the two, because that is what a collar face is: a
# face with both original and cut-created vertices.
# The interactive blue, unchanged. Lightening it was a response to the wrong
# complaint: the background was the problem, and against a 0.96 background
# this blue has ample separation. A lighter body measured 0.70 against that
# background, which is nearly the page itself.
#
# THE COLLAR IS DELIBERATELY THE SAME AS THE OUTER SURFACE HERE. A collar
# face is an outer face that happens to touch the cut plane. In the debug
# view that distinction is the whole point and it gets its own colour; in a
# figure it draws a stripe around the object that a reader will take to mean
# something about the material. The figure says two things, the object and
# the surface the cut made, so it uses two colours. The debug palette in
# cut_utils still separates all three.
FACE_OUTER = (0.3, 0.5, 0.8)
FACE_COLLAR = (0.3, 0.5, 0.8)
FACE_WOUND = (0.82, 0.56, 0.33)

# Edge overlay. The colour is a dark slate rather than black so the edges
# recede slightly against the shaded surface instead of reading as a second
# subject drawn on top of the first.
EDGE_COLOR = glm.vec4(0.13, 0.16, 0.22, 1.0)
EDGE_WIDTH = 1.0


class FigureRenderingSystem(OpenGLStaticMeshRenderingSystem):
    """The stock rendering system plus a hidden-line edge pass.

    REGISTER THIS INSTEAD OF the stock system, never alongside it. Both
    systems filter the same components, and the base class allocates GPU
    buffers in ``on_create_entity``; registering two would run that twice and
    leave the second set of handles pointing at the mesh.

    The second pass redraws exactly what the first pass drew, through the same
    ``get_filtered_components`` and the same renderer calls, so it cannot
    disagree with the filled pass about which faces exist. That matters here
    because the index buffer grows while the blade advances, and an overlay
    that kept its own idea of the draw count would trail the surface by a
    frame or draw faces that are not yet live.

    Edges are drawn with the same lit shader as the surface, with the
    material's own colour and glossiness swapped for the duration of the pass
    and restored after. Killing the glossiness matters: the specular term is
    what would otherwise light an edge brightly enough to break the line.
    """

    def __init__(self, filters, edges=True):
        super().__init__(filters)
        self.draw_edges = bool(edges)

    def on_update_system(self, ts: float):
        super().on_update_system(ts)
        if not self.draw_edges:
            return

        # A line drawn along a filled triangle's own edge fights that triangle
        # for the depth test and breaks up into dashes. The negative offset
        # pulls the lines toward the viewer by a depth slope, which is the
        # standard remedy and is why the lines are continuous.
        gl.glEnable(gl.GL_POLYGON_OFFSET_LINE)
        gl.glPolygonOffset(-1.0, -1.0)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
        gl.glLineWidth(EDGE_WIDTH)

        for components in self.get_filtered_components():
            mesh, material, transform = components
            if len(mesh.attributes) == 0 or material.instance is None:
                continue

            data = material.instance.data
            saved_color, saved_gloss = data.color, data.glossiness
            data.color, data.glossiness = EDGE_COLOR, 0.0
            try:
                OpenGLRenderer().set_pipeline(mesh)
                OpenGLRenderer().set_buffers(mesh)
                OpenGLRenderer().set_bind_groups(material)
                self.update_uniforms(transform.world_matrix, material)
                if mesh.indices is None:
                    OpenGLRenderer().draw(mesh, material)
                else:
                    OpenGLRenderer().draw_indexed(mesh, material)
            finally:
                data.color, data.glossiness = saved_color, saved_gloss

        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
        gl.glPolygonOffset(0.0, 0.0)
        gl.glDisable(gl.GL_POLYGON_OFFSET_LINE)


def apply_background():
    """Clear to the light background. Safe to call before the scene exists."""
    OpenGLRenderer().set_clear_color(BACKGROUND)


def apply_face_palette():
    """Recolour the face categories for a document figure.

    This needs the per-vertex colour path, which the example enables with its
    --debug-colors flag. That flag selects a different shader and adds a
    colour attribute; it changes nothing about the physics, so a run captured
    this way is the same run.
    """
    from tetcut.cutting.cut_utils import set_face_palette
    set_face_palette(outer=FACE_OUTER, collar=FACE_COLLAR, wound=FACE_WOUND)


def light_rig():
    """Return [(position, color, intensity), ...] for the whole rig.

    The caller enrolls the entities, because entity creation belongs to the
    example that owns the scene. pyGandalf's light system accepts up to
    sixteen, and this uses five.
    """
    white = glm.vec3(1.0, 1.0, 1.0)
    return [(pos, white, amount) for pos, amount in LIGHT_RIG]
