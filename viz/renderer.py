from pathlib import Path
from typing import Sequence

import numpy as np
import pyrender
import trimesh


def create_procedural_glasses(width: float = 0.145) -> trimesh.Trimesh:
    """Fallback 3D glasses mesh (frame + bridge + temples) if no .glb/.obj asset is provided."""
    parts = []
    lens_r = width * 0.21
    bridge_w = width * 0.14
    temple_len = width * 0.85

    # Left & Right rims
    for sign in (-1.0, 1.0):
        rim = trimesh.creation.torus(major_radius=lens_r, minor_radius=0.004)
        rim.apply_translation([sign * (lens_r + bridge_w / 2), 0.0, 0.0])
        parts.append(rim)

        # Temples (gagang kacamata mengarah ke -Z menuju telinga)
        temple = trimesh.creation.box(extents=[0.005, 0.006, temple_len])
        temple.apply_translation([
            sign * (2 * lens_r + bridge_w / 2),
            0.005,
            -temple_len / 2,
        ])
        parts.append(temple)

    # Nose bridge
    bridge = trimesh.creation.box(extents=[bridge_w, 0.005, 0.005])
    bridge.apply_translation([0.0, 0.004, 0.0])
    parts.append(bridge)

    glasses = trimesh.util.concatenate(parts)
    glasses.visual.vertex_colors = [25, 25, 30, 255]  # Matte dark frame
    return glasses


def _extract_trimeshes(loaded: trimesh.Trimesh | trimesh.Scene | Sequence[trimesh.Trimesh]) -> list[trimesh.Trimesh]:
    """Normalizes a Trimesh, Scene, or sequence of meshes into a list of non-empty Trimesh parts."""
    if isinstance(loaded, trimesh.Trimesh):
        return [loaded]
    if isinstance(loaded, trimesh.Scene):
        meshes = [m for m in loaded.dump() if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0]
        if not meshes:
            raise ValueError("Loaded 3D scene contains no valid triangle meshes.")
        return meshes
    return [m for m in loaded if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0]


def load_accessory_model(
    path: Path | str,
    auto_normalize: bool = True,
    target_extent: float = 0.16,
) -> list[trimesh.Trimesh]:
    """Loads a 3D model (.obj, .glb, .gltf, .ply, .stl) preserving multi-material parts."""
    loaded = trimesh.load(str(path), process=False)
    meshes = [m.copy() for m in _extract_trimeshes(loaded)]

    if auto_normalize and meshes:
        mins = np.min([m.bounds[0] for m in meshes], axis=0)
        maxs = np.max([m.bounds[1] for m in meshes], axis=0)
        center = (mins + maxs) / 2.0
        extent = float(np.max(maxs - mins))
        scale = target_extent / max(extent, 1e-6)
        for m in meshes:
            m.apply_translation(-center)
            m.apply_scale(scale)

    return meshes


class GlassesVTORenderer:
    def __init__(
        self,
        width: int,
        height: int,
        fov_y: float,
        head_trimesh: trimesh.Trimesh,
        glasses_trimesh: trimesh.Trimesh | trimesh.Scene | Sequence[trimesh.Trimesh],
        glasses_offset: list[float],
        glasses_scale: float = 1.0,
        occlusion_eps: float = 0.004,
    ):
        self.width = width
        self.height = height
        self.occlusion_eps = occlusion_eps
        self.renderer = pyrender.OffscreenRenderer(width, height)

        camera = pyrender.PerspectiveCamera(yfov=fov_y, aspectRatio=width / height)
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)

        self.glasses_offset = np.array(glasses_offset, dtype=np.float32)
        self.glasses_scale = float(glasses_scale)
        self.glasses_local_tf = np.eye(4, dtype=np.float32)
        self._update_local_tf()

        # Scene 1: Head Occluder only (depth pass)
        self.head_scene = pyrender.Scene(bg_color=[0, 0, 0, 0])
        self.head_scene.add(camera, pose=np.eye(4))
        self.head_node = self.head_scene.add(pyrender.Mesh.from_trimesh(head_trimesh))

        # Scene 2: Accessory meshes (RGBA + depth pass)
        self.glasses_scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.45, 0.45, 0.45])
        self.glasses_scene.add(camera, pose=np.eye(4))
        self.glasses_scene.add(light, pose=np.eye(4))
        self.glasses_root = pyrender.Node(name="accessory_root", matrix=np.eye(4))
        self.glasses_scene.add_node(self.glasses_root)
        self.glasses_part_nodes: list[pyrender.Node] = []
        self.set_glasses_mesh(glasses_trimesh, glasses_offset, glasses_scale)

    def _update_local_tf(self) -> None:
        self.glasses_local_tf = np.eye(4, dtype=np.float32)
        self.glasses_local_tf[:3, :3] *= self.glasses_scale
        self.glasses_local_tf[:3, 3] = self.glasses_offset

    def adjust_transform(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        scale_factor: float = 1.0,
    ) -> None:
        """Adjusts the active 3D accessory offset (meters) and scale interactively."""
        self.glasses_offset[0] += dx
        self.glasses_offset[1] += dy
        self.glasses_offset[2] += dz
        self.glasses_scale = float(np.clip(self.glasses_scale * scale_factor, 0.1, 5.0))
        self._update_local_tf()

    def set_glasses_mesh(
        self,
        glasses_trimesh: trimesh.Trimesh | trimesh.Scene | Sequence[trimesh.Trimesh],
        glasses_offset: Sequence[float] | None = None,
        glasses_scale: float | None = None,
    ) -> None:
        """Replaces the rendered 3D accessory mesh(es) without recreating the offscreen renderer."""
        for node in self.glasses_part_nodes:
            self.glasses_scene.remove_node(node)
        self.glasses_part_nodes.clear()

        if glasses_offset is not None:
            self.glasses_offset = np.array(glasses_offset, dtype=np.float32)
        if glasses_scale is not None:
            self.glasses_scale = float(glasses_scale)
        self._update_local_tf()

        for idx, submesh in enumerate(_extract_trimeshes(glasses_trimesh)):
            py_mesh = pyrender.Mesh.from_trimesh(submesh, smooth=True)
            node = pyrender.Node(name=f"accessory_part_{idx}", mesh=py_mesh)
            self.glasses_scene.add_node(node, parent_node=self.glasses_root)
            self.glasses_part_nodes.append(node)

    def render_overlay(self, frame_bgr: np.ndarray, head_pose: np.ndarray) -> np.ndarray:
        """Renders 3D object occluded by GNM head and composites onto the OpenCV frame."""
        self.head_scene.set_pose(self.head_node, pose=head_pose)
        self.glasses_scene.set_pose(self.glasses_root, pose=head_pose @ self.glasses_local_tf)

        # Pass 1: Depth of GNM head
        _, head_depth = self.renderer.render(self.head_scene)

        # Pass 2: RGBA and depth of 3D object
        glasses_rgba, glasses_depth = self.renderer.render(
            self.glasses_scene, flags=pyrender.RenderFlags.RGBA
        )

        # Depth test: keep object pixels that are in front of the GNM head mesh
        has_glasses = glasses_depth > 0.0
        not_occluded = (head_depth == 0.0) | (glasses_depth <= head_depth + self.occlusion_eps)
        visible_mask = has_glasses & not_occluded

        if not np.any(visible_mask):
            return frame_bgr

        # Alpha-blend RGB (convert RGBA -> BGR for OpenCV)
        out = frame_bgr.copy()
        alpha = (glasses_rgba[:, :, 3:4].astype(np.float32) / 255.0) * visible_mask[:, :, None]
        glasses_bgr = glasses_rgba[:, :, :3][:, :, ::-1].astype(np.float32)

        blended = alpha * glasses_bgr + (1.0 - alpha) * out.astype(np.float32)
        return blended.astype(np.uint8)

    def close(self):
        self.renderer.delete()
