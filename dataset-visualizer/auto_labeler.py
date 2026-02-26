"""
Auto Labeler Module

Takes any directory of images as input (extracted frames, uploaded JPEGs, or any
existing image folder), runs object detection, generates YOLO-format annotation
files with user-configured class mappings, and outputs a complete YOLOv8-compatible
dataset with train/val split.

Usage:
    This module is imported by server.py and exposes functions for the API endpoints.
    It is not meant to be run standalone.
"""

import json
import os
import random
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

# Optional imports — gracefully degrade if not available
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

import model_manager


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_datasets_dir: Path = Path(__file__).parent / "datasets"

# Threading event used to signal cancellation of a running labeling job.
# When set, the run_labeling generator will stop at the next iteration.
_cancel_event = threading.Event()


def get_datasets_dir() -> Path:
    """Return the current datasets output directory."""
    return _datasets_dir


def set_datasets_dir(new_dir: str) -> Path:
    """Set the datasets output directory.

    Args:
        new_dir: Absolute or relative path for the datasets directory.

    Returns:
        The resolved Path that was set.
    """
    global _datasets_dir
    _datasets_dir = Path(new_dir).resolve()
    return _datasets_dir


def request_stop() -> None:
    """Signal the running labeling job to stop after the current image."""
    _cancel_event.set()


def is_running() -> bool:
    """Return True if a labeling job is currently in progress (cancel not set
    does NOT guarantee running — this is used to indicate the flag state)."""
    return not _cancel_event.is_set()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log(level: str, message: str) -> str:
    """Create a log NDJSON line."""
    return json.dumps({"type": "log", "level": level, "message": message})


# ---------------------------------------------------------------------------
# Project / Dataset Management
# ---------------------------------------------------------------------------

def list_projects() -> List[dict]:
    """List all existing labeler projects.

    Returns:
        List of project metadata dicts.
    """
    projects = []
    if not _datasets_dir.exists():
        return projects

    for entry in sorted(_datasets_dir.iterdir()):
        if entry.is_dir():
            meta_path = entry / "project.json"
            if meta_path.exists():
                try:
                    with open(meta_path, "r") as f:
                        meta = json.load(f)
                    meta["path"] = str(entry)
                    projects.append(meta)
                except Exception:
                    projects.append({
                        "name": entry.name,
                        "path": str(entry),
                        "created": datetime.fromtimestamp(
                            entry.stat().st_ctime
                        ).isoformat(),
                    })
            else:
                projects.append({
                    "name": entry.name,
                    "path": str(entry),
                    "created": datetime.fromtimestamp(
                        entry.stat().st_ctime
                    ).isoformat(),
                })

    return projects


def get_project(project_name: str) -> Optional[dict]:
    """Get metadata for a specific project.

    Args:
        project_name: Name of the project.

    Returns:
        Project metadata dict, or None if not found.
    """
    project_dir = _datasets_dir / project_name
    if not project_dir.exists():
        return None

    meta_path = project_dir / "project.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
        meta["path"] = str(project_dir)
        return meta

    return {
        "name": project_name,
        "path": str(project_dir),
    }


def create_project(
    project_name: str,
    class_names: List[str],
    class_map: Dict[str, int],
    model_type: str = "florence2",
    model_key: str = "",
    task_key: str = "od",
    text_input: str = "",
    output_dir: Optional[str] = None,
) -> dict:
    """Create a new auto-labeler project directory.

    Args:
        project_name: Name for the project (used as directory name).
        class_names: Ordered list of output class names.
        class_map: Mapping from detected label to class index.
        model_type: 'florence2' or 'yolo'.
        model_key: Model identifier.
        task_key: Detection task key.
        text_input: Text input for open-vocab tasks.
        output_dir: Optional override for the projects output directory.
            If provided, updates the global datasets dir for this and
            future calls.

    Returns:
        Project metadata dict.
    """
    if output_dir:
        set_datasets_dir(output_dir)

    # Sanitize project name
    safe_name = "".join(
        c if c.isalnum() or c in "-_" else "_" for c in project_name
    ).strip("_")
    if not safe_name:
        raise ValueError("Invalid project name")

    project_dir = _datasets_dir / safe_name
    if project_dir.exists():
        raise ValueError(f"Project '{safe_name}' already exists")

    # Create directory structure
    _datasets_dir.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir()
    (project_dir / "images" / "all").mkdir(parents=True)
    (project_dir / "labels" / "all").mkdir(parents=True)

    metadata = {
        "name": safe_name,
        "created": datetime.now().isoformat(),
        "status": "created",
        "model_type": model_type,
        "model_key": model_key,
        "task_key": task_key,
        "text_input": text_input,
        "class_names": class_names,
        "class_map": class_map,
        "stats": {
            "images_processed": 0,
            "images_saved": 0,
            "total_detections": 0,
        },
        "path": str(project_dir),
    }

    with open(project_dir / "project.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def save_detection_frame(
    project_dir: Path,
    image: "Image.Image",
    annotations: List[Tuple[int, float, float, float, float, str, float]],
    frame_id: str,
    jpeg_quality: int = 95,
) -> Tuple[str, str]:
    """Save a detected frame and its YOLO annotation file.

    Args:
        project_dir: Path to the project directory.
        image: PIL Image to save.
        annotations: List of (class_id, xc, yc, w, h, label, conf).
        frame_id: Unique frame identifier (used as filename stem).
        jpeg_quality: JPEG quality for saving.

    Returns:
        Tuple of (image_filename, label_filename).
    """
    img_filename = f"{frame_id}.jpg"
    lbl_filename = f"{frame_id}.txt"

    img_path = project_dir / "images" / "all" / img_filename
    lbl_path = project_dir / "labels" / "all" / lbl_filename

    # Save image
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(img_path, "JPEG", quality=jpeg_quality)

    # Save YOLO label
    with open(lbl_path, "w") as f:
        for cls_id, xc, yc, w, h, _label, _conf in annotations:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    return img_filename, lbl_filename


def finalize_dataset(
    project_name: str,
    split_ratio: float = 0.8,
) -> dict:
    """Finalize a project into a proper YOLOv8 dataset.

    Moves images from all/ to train/ and val/ based on split_ratio,
    generates data.yaml, and creates a manifest.

    Args:
        project_name: Name of the project.
        split_ratio: Fraction of images for training (0.0-1.0).

    Returns:
        Dict with finalization stats.
    """
    project_dir = _datasets_dir / project_name
    if not project_dir.exists():
        raise ValueError(f"Project '{project_name}' not found")

    # Load project metadata
    meta_path = project_dir / "project.json"
    with open(meta_path, "r") as f:
        metadata = json.load(f)

    class_names = metadata.get("class_names", [])
    all_images_dir = project_dir / "images" / "all"
    all_labels_dir = project_dir / "labels" / "all"

    # Collect all image files
    image_files = sorted([
        f for f in all_images_dir.iterdir()
        if f.suffix.lower() in model_manager.IMAGE_EXTENSIONS
    ])

    if not image_files:
        raise ValueError("No images found in project. Run processing first.")

    # Create train/val directories
    for split in ("train", "val"):
        (project_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (project_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Shuffle and split
    random.shuffle(image_files)
    split_idx = int(len(image_files) * split_ratio)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    # Move files
    train_count = 0
    val_count = 0

    for img_file in train_files:
        lbl_file = all_labels_dir / (img_file.stem + ".txt")
        dst_img = project_dir / "images" / "train" / img_file.name
        dst_lbl = project_dir / "labels" / "train" / lbl_file.name

        shutil.move(str(img_file), str(dst_img))
        if lbl_file.exists():
            shutil.move(str(lbl_file), str(dst_lbl))
        train_count += 1

    for img_file in val_files:
        lbl_file = all_labels_dir / (img_file.stem + ".txt")
        dst_img = project_dir / "images" / "val" / img_file.name
        dst_lbl = project_dir / "labels" / "val" / lbl_file.name

        shutil.move(str(img_file), str(dst_img))
        if lbl_file.exists():
            shutil.move(str(lbl_file), str(dst_lbl))
        val_count += 1

    # Clean up empty all/ directories
    try:
        if all_images_dir.exists() and not any(all_images_dir.iterdir()):
            all_images_dir.rmdir()
        if all_labels_dir.exists() and not any(all_labels_dir.iterdir()):
            all_labels_dir.rmdir()
    except OSError:
        pass

    # Generate data.yaml
    data_yaml = {
        "path": str(project_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }

    data_yaml_path = project_dir / "data.yaml"
    if HAS_YAML:
        with open(data_yaml_path, "w") as f:
            yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)
    else:
        # Manual YAML writing
        with open(data_yaml_path, "w") as f:
            f.write(f"path: {project_dir}\n")
            f.write("train: images/train\n")
            f.write("val: images/val\n")
            f.write(f"nc: {len(class_names)}\n")
            f.write("names:\n")
            for i, name in enumerate(class_names):
                f.write(f"  {i}: {name}\n")

    # Update project metadata
    metadata["status"] = "finalized"
    metadata["split_ratio"] = split_ratio
    metadata["finalized_at"] = datetime.now().isoformat()
    metadata["stats"]["train_images"] = train_count
    metadata["stats"]["val_images"] = val_count
    metadata["data_yaml_path"] = str(data_yaml_path)

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "success": True,
        "train_images": train_count,
        "val_images": val_count,
        "total_images": train_count + val_count,
        "class_names": class_names,
        "data_yaml_path": str(data_yaml_path),
        "project_dir": str(project_dir),
    }


# ---------------------------------------------------------------------------
# Streaming Auto-Labeling Processor
# ---------------------------------------------------------------------------

def run_labeling(settings: dict) -> Generator[str, None, None]:
    """Main streaming processor for auto-labeling images in a directory.

    Scans the input directory for images, runs detection on each, applies
    class mapping, and saves image + YOLO label pairs to the project.

    Args:
        settings: Dict with keys:
            - project_name (str): Name of the project.
            - input_dir (str): Directory containing input images.
            - model_type (str): 'florence2' or 'yolo'.
            - task_key (str): Florence2 task key.
            - text_input (str): Text for open-vocab tasks.
            - conf_threshold (float): Minimum confidence.
            - iou_threshold (float): NMS IoU threshold (YOLO).

    Yields:
        NDJSON strings with processing progress.
    """
    project_name = settings.get("project_name", "")
    input_dir = settings.get("input_dir", "")
    model_type = settings.get("model_type", "florence2")
    task_key = settings.get("task_key", "od")
    text_input = settings.get("text_input", "")
    conf_threshold = settings.get("conf_threshold", 0.3)
    iou_threshold = settings.get("iou_threshold", 0.45)

    # Validate project
    project_dir = _datasets_dir / project_name
    if not project_dir.exists():
        yield _log("error", f"Project '{project_name}' not found")
        return

    # Load project metadata for class map
    meta_path = project_dir / "project.json"
    try:
        with open(meta_path, "r") as f:
            metadata = json.load(f)
    except Exception as e:
        yield _log("error", f"Failed to load project metadata: {e}")
        return

    class_map = metadata.get("class_map", {})
    # Ensure keys are lowercase
    class_map = {k.lower(): v for k, v in class_map.items()}

    # Validate input directory
    if not input_dir:
        yield _log("error", "No input directory specified")
        return

    input_path = Path(input_dir)
    if not input_path.exists():
        yield _log("error", f"Input directory not found: {input_dir}")
        return
    if not input_path.is_dir():
        yield _log("error", f"Input path is not a directory: {input_dir}")
        return

    if not HAS_PIL:
        yield _log("error", "Pillow (PIL) is required for image processing")
        return

    # Check that model is loaded
    if model_type == "florence2":
        status = model_manager.get_model_status()
        if not status.get("florence2", {}).get("loaded", False):
            yield _log("error", "Florence2 model not loaded. Load it first.")
            return
        yield _log("info", f"Using Florence2: {status['florence2'].get('model_id', '')}")
    elif model_type == "yolo":
        status = model_manager.get_model_status()
        if not status.get("yolo", {}).get("loaded", False):
            yield _log("error", "YOLO model not loaded. Load it first.")
            return
        yield _log("info", f"Using YOLO: {status['yolo'].get('model_path', '')}")
    else:
        yield _log("error", f"Unknown model type: {model_type}")
        return

    yield _log("info", f"Project: {project_name}")
    yield _log("info", f"Input directory: {input_dir}")
    yield _log("info", f"Class map: {class_map}")
    yield _log("info", f"Confidence threshold: {conf_threshold}")
    if model_type == "florence2" and task_key in ("open_vocab", "phrase_grounding"):
        yield _log("info", f"Task: {task_key}, Text: '{text_input}'")

    # Discover image files in input directory (recursive)
    image_files = sorted([
        f for f in input_path.rglob("*")
        if f.is_file() and f.suffix.lower() in model_manager.IMAGE_EXTENSIONS
    ])

    if not image_files:
        yield _log("error", f"No image files found in {input_dir}")
        return

    yield _log("info", f"Found {len(image_files)} image(s) to process")

    # Clear any previous cancellation and allow the run to proceed
    _cancel_event.clear()

    # Count existing frames in project to continue numbering
    all_images_dir = project_dir / "images" / "all"
    existing = list(all_images_dir.glob("*.jpg"))
    frame_counter = len(existing)

    total_images_processed = 0
    total_images_saved = 0
    total_detections = 0
    total_skipped = 0

    process_start = time.time()

    for img_idx, image_file in enumerate(image_files):
        # Check for cancellation request
        if _cancel_event.is_set():
            elapsed = time.time() - process_start
            yield _log("warning", "Labeling stopped by user.")
            yield json.dumps({
                "type": "stopped",
                "images_processed": total_images_processed,
                "images_saved": total_images_saved,
                "images_skipped": total_skipped,
                "total_detections": total_detections,
                "elapsed_sec": round(elapsed, 1),
                "project_dir": str(project_dir),
            })
            # Update project metadata with partial results
            try:
                with open(meta_path, "r") as f:
                    metadata = json.load(f)
                metadata["status"] = "partial"
                metadata["stats"]["images_processed"] = total_images_processed
                metadata["stats"]["images_saved"] = total_images_saved
                metadata["stats"]["total_detections"] = total_detections
                metadata["stats"]["input_dir"] = str(input_path)
                metadata["stopped_at"] = datetime.now().isoformat()
                with open(meta_path, "w") as f:
                    json.dump(metadata, f, indent=2)
            except Exception:
                pass
            return

        total_images_processed += 1

        try:
            pil_image = Image.open(str(image_file)).convert("RGB")
        except Exception as e:
            yield _log("warning", f"Failed to open image {image_file.name}: {e}")
            total_skipped += 1
            continue

        # Run detection with class mapping
        detection_result = model_manager.run_detection(
            pil_image,
            model_type=model_type,
            task_key=task_key,
            text_input=text_input,
            class_map=class_map,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )

        annotations = detection_result["annotations"]
        raw_count = detection_result["raw_count"]
        filtered_labels = detection_result["filtered_labels"]

        if annotations:
            frame_counter += 1
            total_images_saved += 1
            total_detections += len(annotations)

            frame_id = f"{project_name}_{frame_counter:08d}"
            save_detection_frame(project_dir, pil_image, annotations, frame_id)

            # Generate annotated thumbnail for preview
            thumbnail = model_manager.generate_thumbnail(
                pil_image, annotations
            )
            yield json.dumps({
                "type": "frame",
                "frame_id": frame_id,
                "source": image_file.name,
                "detections": len(annotations),
                "labels": [a[5] for a in annotations],
                "class_ids": [a[0] for a in annotations],
                "thumbnail": thumbnail,
            })
        else:
            total_skipped += 1
            # Distinguish between "model found nothing" vs "all filtered by class map"
            if raw_count > 0 and filtered_labels:
                reason = "all_filtered"
                yield json.dumps({
                    "type": "skipped",
                    "filename": image_file.name,
                    "reason": reason,
                    "raw_detections": raw_count,
                    "filtered_labels": filtered_labels,
                })
            else:
                reason = "no_detections"
                yield json.dumps({
                    "type": "skipped",
                    "filename": image_file.name,
                    "reason": reason,
                })

        # Periodic progress update (every 5 images)
        if total_images_processed % 5 == 0 or img_idx == len(image_files) - 1:
            elapsed = time.time() - process_start
            rate = total_images_processed / elapsed if elapsed > 0 else 0
            yield json.dumps({
                "type": "progress",
                "images_processed": total_images_processed,
                "images_total": len(image_files),
                "images_saved": total_images_saved,
                "images_skipped": total_skipped,
                "total_detections": total_detections,
                "elapsed_sec": round(elapsed, 1),
                "rate_per_sec": round(rate, 2),
                "progress_pct": round(
                    total_images_processed / len(image_files) * 100, 1
                ),
            })

    # Update project metadata
    try:
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        metadata["status"] = "processed"
        metadata["stats"]["images_processed"] = total_images_processed
        metadata["stats"]["images_saved"] = total_images_saved
        metadata["stats"]["total_detections"] = total_detections
        metadata["stats"]["input_dir"] = str(input_path)
        metadata["processed_at"] = datetime.now().isoformat()
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
    except Exception as e:
        yield _log("error", f"Failed to update project metadata: {e}")

    elapsed = time.time() - process_start

    # Final summary
    yield json.dumps({
        "type": "complete",
        "images_processed": total_images_processed,
        "images_saved": total_images_saved,
        "images_skipped": total_skipped,
        "total_detections": total_detections,
        "elapsed_sec": round(elapsed, 1),
        "project_dir": str(project_dir),
    })
    yield _log(
        "success",
        f"Labeling complete: {total_images_saved}/{total_images_processed} images saved "
        f"with {total_detections} detections in {elapsed:.1f}s"
    )
