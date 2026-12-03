import argparse
from pathlib import Path
import time
import cv2
import trimesh

import config
from core.tracker import FacePoseTracker
from core.gnm_head import GNMHeadModel
from viz.renderer import (
    GlassesVTORenderer,
    create_procedural_glasses,
    load_accessory_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GNM Head 3D Virtual Try-On (.obj / .glb / procedural)."
    )
    parser.add_argument(
        "--model",
        "--obj",
        dest="model",
        type=Path,
        default=None,
        help="Path ke file 3D (.obj, .glb, .gltf, .ply, .stl) yang akan dirender.",
    )
    parser.add_argument(
        "--offset",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Offset awal objek relatif terhadap pusat kepala GNM dalam meter.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=config.GLASSES_SCALE,
        help="Skala awal objek 3D (default: 1.0).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Jangan auto-center & normalisasi ukuran file .obj ke skala kepala (0.16 m).",
    )
    parser.add_argument(
        "--procedural",
        action="store_true",
        help="Gunakan kacamata prosedural bawaan sebagai model awal.",
    )
    return parser.parse_args()


def discover_models(args: argparse.Namespace) -> list[dict]:
    """Collects available 3D models (.obj/.glb/procedural) and their default offsets."""
    entries: list[dict] = []
    seen: set[Path] = set()

    def add_file(path: Path, auto_normalize: bool, custom_offset: list[float] | None = None):
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            return
        seen.add(resolved)
        offset = list(
            custom_offset
            if custom_offset is not None
            else config.PRESET_OFFSETS.get(resolved.stem, config.GLASSES_OFFSET)
        )
        entries.append({
            "name": resolved.name,
            "path": resolved,
            "offset": offset,
            "auto_normalize": auto_normalize,
        })

    if args.model is not None:
        if not args.model.exists():
            raise FileNotFoundError(f"Model file not found: {args.model}")
        add_file(args.model, auto_normalize=not args.no_normalize, custom_offset=args.offset)

    if config.GLASSES_MODEL_PATH.exists():
        add_file(config.GLASSES_MODEL_PATH, auto_normalize=not args.no_normalize, custom_offset=args.offset)

    if config.ASSETS_DIR.exists():
        for p in sorted(config.ASSETS_DIR.iterdir()):
            if p.suffix.lower() in config.SUPPORTED_MODEL_EXTS:
                add_file(p, auto_normalize=not args.no_normalize, custom_offset=args.offset)

    if config.WEB_OBJECTS_DIR.exists():
        for p in sorted(config.WEB_OBJECTS_DIR.iterdir()):
            if p.suffix.lower() in config.SUPPORTED_MODEL_EXTS:
                is_preset = p.stem in config.PRESET_OFFSETS
                add_file(
                    p,
                    auto_normalize=(not is_preset) and (not args.no_normalize),
                    custom_offset=args.offset if args.model is None else None,
                )

    procedural_entry = {
        "name": "procedural_glasses",
        "path": None,
        "offset": list(args.offset if args.offset is not None else config.GLASSES_OFFSET),
        "auto_normalize": False,
    }
    if args.procedural:
        entries.insert(0, procedural_entry)
    else:
        entries.append(procedural_entry)
    return entries


def load_entry_meshes(entry: dict) -> list[trimesh.Trimesh]:
    path: Path | None = entry["path"]
    if path is None:
        return [create_procedural_glasses()]
    return load_accessory_model(
        path,
        auto_normalize=entry["auto_normalize"],
        target_extent=config.AUTO_NORMALIZE_EXTENT,
    )


def main():
    args = parse_args()
    models = discover_models(args)
    active_idx = 0
    active_entry = models[active_idx]
    meshes = load_entry_meshes(active_entry)
    print(f"[INFO] Active 3D model: {active_entry['name']} ({len(meshes)} part(s))")

    tracker = FacePoseTracker(config.FACE_LANDMARKER_PATH)
    gnm_head = GNMHeadModel(scale=config.GNM_SCALE)

    renderer = GlassesVTORenderer(
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        fov_y=config.CAMERA_FOV_Y_RAD,
        head_trimesh=gnm_head.mesh,
        glasses_trimesh=meshes,
        glasses_offset=active_entry["offset"],
        glasses_scale=args.scale,
        occlusion_eps=config.OCCLUSION_EPSILON,
    )

    cap = cv2.VideoCapture(config.CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {config.CAMERA_ID}.")

    start_time = time.monotonic()
    prev_time = start_time
    move_step = 0.004

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # Mirror view for natural VTO feel
            timestamp_ms = int((time.monotonic() - start_time) * 1000)

            pose_matrix, _ = tracker.process(frame, timestamp_ms)
            if pose_matrix is not None:
                frame = renderer.render_overlay(frame, pose_matrix)

            now = time.monotonic()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            off = renderer.glasses_offset
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | {active_entry['name']}",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 160),
                2,
            )
            cv2.putText(
                frame,
                f"Pos: ({off[0]:+.3f}, {off[1]:+.3f}, {off[2]:+.3f}) Scale: {renderer.glasses_scale:.2f}",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 235, 220),
                1,
            )
            cv2.putText(
                frame,
                "[/]: model | WASD/ZX: move | +/-: scale | R: reset | Q: quit",
                (12, config.FRAME_HEIGHT - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 210, 200),
                1,
            )

            cv2.imshow("GNM Head - 3D Virtual Try-On", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("]"), ord("n")):
                active_idx = (active_idx + 1) % len(models)
                active_entry = models[active_idx]
                renderer.set_glasses_mesh(
                    load_entry_meshes(active_entry),
                    glasses_offset=active_entry["offset"],
                    glasses_scale=args.scale,
                )
            elif key in (ord("["), ord("p")):
                active_idx = (active_idx - 1) % len(models)
                active_entry = models[active_idx]
                renderer.set_glasses_mesh(
                    load_entry_meshes(active_entry),
                    glasses_offset=active_entry["offset"],
                    glasses_scale=args.scale,
                )
            elif key == ord("a"):
                renderer.adjust_transform(dx=-move_step)
            elif key == ord("d"):
                renderer.adjust_transform(dx=move_step)
            elif key == ord("w"):
                renderer.adjust_transform(dy=move_step)
            elif key == ord("s"):
                renderer.adjust_transform(dy=-move_step)
            elif key == ord("z"):
                renderer.adjust_transform(dz=-move_step)
            elif key == ord("x"):
                renderer.adjust_transform(dz=move_step)
            elif key in (ord("+"), ord("=")):
                renderer.adjust_transform(scale_factor=1.05)
            elif key in (ord("-"), ord("_")):
                renderer.adjust_transform(scale_factor=0.95)
            elif key == ord("r"):
                renderer.set_glasses_mesh(
                    load_entry_meshes(active_entry),
                    glasses_offset=active_entry["offset"],
                    glasses_scale=args.scale,
                )
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        renderer.close()


if __name__ == "__main__":
    main()
