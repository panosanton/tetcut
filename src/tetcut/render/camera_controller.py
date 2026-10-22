"""
Camera controller with the navigation tweaks this project needs.

pyGandalf's `CameraControllerSystem` is left untouched; this subclass overrides
`on_update_entity` to add three things, all of which matter when inspecting a
cut mesh closely:

1. **Frame-rate-independent rotation.** Upstream multiplies the mouse delta by
   the frame time, so at 20 fps a small mouse movement swings the camera
   several times further than at 60 fps. Rotation should follow pixels moved,
   not time elapsed, so a fixed reference frame time is used instead. This is
   an upstream defect rather than a preference, and it is worth reporting.
2. **Fine movement.** Holding the middle mouse button scales translation to
   20%, for positioning the camera close to a wound surface.
3. **Space / Left-Shift** as additional up / down, alongside Q / E.

Translation keys and the mouse-look maths are otherwise identical to upstream.
"""

import glfw
import glm

from pyGandalf.core.input_manager import InputManager
from pyGandalf.core.event_manager import EventManager, EventType
from pyGandalf.scene.entity import Entity
from pyGandalf.scene.components import Component
from pyGandalf.systems.camera_controller_system import CameraControllerSystem

#: Rotation is scaled by this instead of the real frame time, so sensitivity
#: matches the historical 60 fps feel at any frame rate.
_ROT_REF_TS = 1.0 / 60.0

#: Translation multiplier while the middle mouse button is held.
_FINE_FACTOR = 0.2


class TetCutCameraControllerSystem(CameraControllerSystem):
    """`CameraControllerSystem` with fine movement and fps-independent look."""

    def on_update_entity(self, ts, entity: Entity,
                         components: Component | tuple[Component]):
        camera_controller, camera, transform = components

        if InputManager().get_key_down(glfw.MOUSE_BUTTON_2) and camera.primary:
            velocity = camera_controller.movement_speed * ts
            if InputManager().get_key_down(glfw.MOUSE_BUTTON_3):
                velocity *= _FINE_FACTOR
            if InputManager().get_key_down(glfw.KEY_W):
                transform.translation += camera_controller.front * velocity
            if InputManager().get_key_down(glfw.KEY_S):
                transform.translation -= camera_controller.front * velocity
            if InputManager().get_key_down(glfw.KEY_A):
                transform.translation -= camera_controller.right * velocity
            if InputManager().get_key_down(glfw.KEY_D):
                transform.translation += camera_controller.right * velocity
            if InputManager().get_key_down(glfw.KEY_Q):
                transform.translation -= camera_controller.up * velocity
            if InputManager().get_key_down(glfw.KEY_E):
                transform.translation += camera_controller.up * velocity
            if InputManager().get_key_down(glfw.KEY_SPACE):
                transform.translation += camera_controller.up * velocity
            if InputManager().get_key_down(glfw.KEY_LEFT_SHIFT):
                transform.translation -= camera_controller.up * velocity

        def on_mouse_move(x, y, width, height) -> None:
            if InputManager().get_key_down(glfw.MOUSE_BUTTON_2) and camera.primary:
                dx = x - camera_controller.prev_mouse_x
                dy = y - camera_controller.prev_mouse_y

                invert_value = -1.0 if self.invert_controls else 1.0

                dx *= invert_value * camera_controller.mouse_sensitivity * _ROT_REF_TS
                dy *= -invert_value * camera_controller.mouse_sensitivity * _ROT_REF_TS

                camera_controller.yaw += dx
                camera_controller.pitch += dy

                glm.clamp(camera_controller.pitch, -89.0, 89.0)

                front = glm.vec3()
                front.x = glm.cos(glm.radians(camera_controller.yaw)) * glm.cos(glm.radians(camera_controller.pitch))
                front.y = glm.sin(glm.radians(camera_controller.pitch))
                front.z = glm.sin(glm.radians(-camera_controller.yaw)) * glm.cos(glm.radians(camera_controller.pitch))
                camera_controller.front = invert_value * glm.normalize(front)

                camera_controller.right = invert_value * glm.normalize(
                    glm.cross(camera_controller.front, -camera_controller.world_up))
                camera_controller.up = -invert_value * glm.normalize(
                    glm.cross(camera_controller.right, camera_controller.front))

                transform.rotation += glm.vec3(-dy, dx, 0)

            camera_controller.prev_mouse_x = x
            camera_controller.prev_mouse_y = y

        EventManager().attach_callback(EventType.MOUSE_MOTION, on_mouse_move)
