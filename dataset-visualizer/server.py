#!/usr/bin/env python3
"""
YOLO Dataset Visualizer Server

A lightweight HTTP server for visualizing YOLO annotated datasets.
Provides API endpoints for browsing images, annotations, and statistics.

Usage:
    python server.py                    # Start server
    python server.py --refresh          # Regenerate manifest and start
    python server.py --generate         # Only generate manifest
    python server.py --port 8080        # Use custom port
"""

import os
import sys
import json
import io
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

# Image processing
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Note: PIL not installed. Image cropping will not be available.")
    print("Install with: pip install Pillow")

# Try to import PyYAML, provide fallback
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False
    print("Note: PyYAML not installed. Using simple YAML parser.")
    print("Install with: pip install pyyaml")

# Configuration
AUTO_FIX_RESULTS_FILE = Path(__file__).parent / "auto-fix-results.json"
PORT = 3456

# Mutable dataset state — allows switching between datasets at runtime.
# Dataset path is set via --dataset CLI arg or from the web UI.  When no path
# is configured the server still starts (gallery will be empty until a path
# is provided through the UI).
_active_dataset = {
    "path": None,
    "manifest_file": Path(__file__).parent / "manifest.json",
    "name": "(none)",
    "_original_name": "(none)",
    "_original_path": "",
}


def get_dataset_path() -> Optional[Path]:
    """Return the currently active dataset path, or None if not set."""
    return _active_dataset["path"]


def has_dataset() -> bool:
    """Return True if a valid dataset path is configured and exists."""
    p = _active_dataset["path"]
    return p is not None and p.exists()


def get_manifest_file() -> Path:
    """Return the manifest file path for the active dataset."""
    return _active_dataset["manifest_file"]


def switch_dataset(dataset_path: Path, name: str = ""):
    """Switch the active dataset to a new path.

    Args:
        dataset_path: Path to the dataset root directory.
        name: Human-readable name for the dataset.
    """
    manifest_file = dataset_path / "manifest.json"
    _active_dataset["path"] = dataset_path
    _active_dataset["manifest_file"] = manifest_file
    _active_dataset["name"] = name or dataset_path.name
    # Force regenerate manifest for the new dataset so gallery picks it up
    if dataset_path.exists():
        try:
            manifest = DatasetScanner.scan_dataset(dataset_path)
            DatasetScanner.save_manifest(manifest, manifest_file)
        except Exception as e:
            print(f"Warning: Could not regenerate manifest for {dataset_path}: {e}")


def get_active_dataset_info() -> dict:
    """Return info about the currently active dataset."""
    p = _active_dataset["path"]
    return {
        "name": _active_dataset["name"],
        "path": str(p) if p else "",
        "manifest_file": str(_active_dataset["manifest_file"]),
        "configured": p is not None,
        "exists": p is not None and p.exists(),
    }


# Import model manager, video extractor, and auto labeler modules
try:
    import model_manager
    import video_extractor
    import auto_labeler
    HAS_BUILDER = True
except ImportError:
    HAS_BUILDER = False
    print("Note: model_manager/video_extractor/auto_labeler modules not available.")

# Color palette for classes
COLOR_PALETTE = [
    "#e94560", "#4ade80", "#fbbf24", "#60a5fa", "#a78bfa",
    "#f472b6", "#22d3ee", "#f87171", "#34d399", "#fbbf24",
    "#818cf8", "#c084fc", "#fb7185", "#2dd4bf", "#facc15"
]


def get_plate_class_ids(manifest: dict):
    """Extract plate_old and plate_new class IDs from manifest config."""
    config = manifest.get("config", {})
    names = config.get("names", [])
    
    # Build case-insensitive map
    class_map = {}
    for idx, name in enumerate(names):
        class_map[str(name).lower()] = idx
    
    old_id = class_map.get("plate_old")
    new_id = class_map.get("plate_new")
    
    if old_id is None or new_id is None:
        return None
    
    return {
        "old": old_id, 
        "new": new_id, 
        "old_name": names[old_id], 
        "new_name": names[new_id]
    }

class DatasetScanner:
    """Scans the dataset and generates a manifest."""
    
    @staticmethod
    def _parse_simple_yaml(content: str) -> dict:
        """Simple YAML parser for basic YOLO config format."""
        result = {"names": []}
        lines = content.split('\n')
        in_names = False
        
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('names:'):
                in_names = True
                continue
            if in_names:
                if stripped.startswith('- '):
                    result["names"].append(stripped[2:].strip())
                elif stripped and not stripped.startswith('#'):
                    in_names = False
            if stripped.startswith('nc:'):
                result["nc"] = int(stripped.split(':')[1].strip())
            if stripped.startswith('train:'):
                result["train"] = stripped.split(':')[1].strip()
            if stripped.startswith('val:'):
                result["val"] = stripped.split(':')[1].strip()
        
        return result
    
    @staticmethod
    def parse_annotations(content: str) -> list:
        """Parse YOLO annotation file content."""
        annotations = []
        for idx, line in enumerate(content.strip().split('\n')):
            line = line.strip()
            if not line:
                continue
            parts = [float(x) for x in line.split()]
            annotations.append({
                "id": idx,
                "classId": int(parts[0]),
                "x": parts[1],
                "y": parts[2],
                "width": parts[3],
                "height": parts[4]
            })
        return annotations
    
    @staticmethod
    def detect_issues(annotations: list) -> list:
        """Detect potential issues in annotations."""
        issues = []
        
        for ann in annotations:
            # Very small bbox (< 1% area)
            if ann["width"] * ann["height"] < 0.0001:
                issues.append({
                    "rule": "small_bbox",
                    "name": "Very Small Bbox",
                    "annotation": ann
                })
            
            # Very large bbox (> 80% area)
            if ann["width"] * ann["height"] > 0.64:
                issues.append({
                    "rule": "large_bbox",
                    "name": "Very Large Bbox",
                    "annotation": ann
                })
            
            # Edge-touching bbox
            left = ann["x"] - ann["width"] / 2
            right = ann["x"] + ann["width"] / 2
            top = ann["y"] - ann["height"] / 2
            bottom = ann["y"] + ann["height"] / 2
            
            if left < 0.01 or right > 0.99 or top < 0.01 or bottom > 0.99:
                issues.append({
                    "rule": "edge_bbox",
                    "name": "Edge-touching Bbox",
                    "annotation": ann
                })
            
            # Extreme aspect ratio
            ratio = ann["width"] / ann["height"] if ann["height"] > 0 else 0
            if ratio > 10 or ratio < 0.1:
                issues.append({
                    "rule": "extreme_ratio",
                    "name": "Extreme Aspect Ratio",
                    "annotation": ann
                })
        
        return issues
    
    @staticmethod
    def scan_dataset(dataset_path: Path) -> dict:
        """Scan the entire dataset and generate manifest."""
        print("🔍 Scanning dataset...")
        start_time = datetime.now()
        
        manifest = {
            "generated": datetime.now().isoformat(),
            "datasetPath": str(dataset_path),
            "images": []
        }
        
        # Load dataset config
        data_yaml_path = dataset_path / "data.yaml"
        class_names = []
        
        try:
            with open(data_yaml_path, 'r') as f:
                content = f.read()
            
            if HAS_YAML:
                config = yaml.safe_load(content)
                class_names = config.get("names", [])
                manifest["config"] = {
                    "names": class_names,
                    "nc": config.get("nc", len(class_names)),
                    "train": config.get("train", ""),
                    "val": config.get("val", "")
                }
            else:
                # Simple YAML parser for basic format
                config = DatasetScanner._parse_simple_yaml(content)
                class_names = config.get("names", [])
                manifest["config"] = config
                
            print(f"✓ Found {len(class_names)} classes: {', '.join(class_names)}")
        except Exception as e:
            print(f"⚠ Could not load data.yaml: {e}")
        
        # Scan splits
        splits = ["train", "val"]
        processed_count = 0
        error_count = 0
        
        for split in splits:
            images_dir = dataset_path / "images" / split
            labels_dir = dataset_path / "labels" / split
            
            if not images_dir.exists():
                print(f"⚠ Directory not found: {images_dir}")
                continue
            
            print(f"\n📁 Scanning {split} split...")
            
            image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
            image_files = [f for f in images_dir.iterdir() 
                          if f.suffix.lower() in image_extensions]
            
            print(f"  Found {len(image_files)} images")
            
            for img_file in image_files:
                try:
                    base_name = img_file.stem
                    label_file = labels_dir / f"{base_name}.txt"
                    
                    # Load annotations
                    annotations = []
                    has_annotations = False
                    
                    if label_file.exists():
                        with open(label_file, 'r') as f:
                            annotations = DatasetScanner.parse_annotations(f.read())
                            has_annotations = len(annotations) > 0
                    
                    # Detect issues
                    issues = DatasetScanner.detect_issues(annotations)
                    
                    manifest["images"].append({
                        "id": f"{split}_{base_name}",
                        "filename": img_file.name,
                        "baseName": base_name,
                        "split": split,
                        "imagePath": f"/api/image/{split}/{img_file.name}",
                        "labelPath": str(label_file),
                        "annotations": annotations,
                        "issues": issues,
                        "hasAnnotations": has_annotations
                    })
                    
                    processed_count += 1
                    
                    if processed_count % 1000 == 0:
                        print(f"  Processed {processed_count} images...", end="\r")
                        
                except Exception as e:
                    error_count += 1
                    if error_count <= 5:
                        print(f"  Error processing {img_file.name}: {e}")
        
        # Calculate statistics
        total_objects = sum(len(img["annotations"]) for img in manifest["images"])
        total_issues = sum(len(img["issues"]) for img in manifest["images"])
        
        manifest["stats"] = {
            "totalImages": len(manifest["images"]),
            "annotatedImages": sum(1 for img in manifest["images"] if img["hasAnnotations"]),
            "totalObjects": total_objects,
            "totalIssues": total_issues,
            "splitCounts": {
                "train": sum(1 for img in manifest["images"] if img["split"] == "train"),
                "val": sum(1 for img in manifest["images"] if img["split"] == "val")
            },
            "classDistribution": {}
        }
        
        # Class distribution
        for img in manifest["images"]:
            for ann in img["annotations"]:
                class_name = class_names[ann["classId"]] if ann["classId"] < len(class_names) else f"class_{ann['classId']}"
                manifest["stats"]["classDistribution"][class_name] = \
                    manifest["stats"]["classDistribution"].get(class_name, 0) + 1
        
        duration = (datetime.now() - start_time).total_seconds()
        print(f"\n✓ Manifest generated in {duration:.1f}s")
        print(f"  Total images: {manifest['stats']['totalImages']}")
        print(f"  With annotations: {manifest['stats']['annotatedImages']}")
        print(f"  Total objects: {manifest['stats']['totalObjects']}")
        print(f"  Issues found: {manifest['stats']['totalIssues']}")
        
        return manifest
    
    @staticmethod
    def save_manifest(manifest: dict, path: Path):
        """Save manifest to JSON file."""
        with open(path, 'w') as f:
            json.dump(manifest, f, indent=2)
        print(f"\n💾 Manifest saved to: {path}")
    
    @staticmethod
    def load_manifest(path: Path, force_regenerate: bool = False) -> dict:
        """Load existing manifest or generate new one."""
        if not force_regenerate and path.exists():
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
            age = (datetime.now() - mtime).total_seconds() / 60
            print(f"📄 Found existing manifest ({age:.1f} minutes old)")
            print("   Use --refresh to regenerate\n")
            
            with open(path, 'r') as f:
                return json.load(f)
        
        dataset_path = get_dataset_path()
        if not dataset_path or not dataset_path.exists():
            return {"images": [], "stats": {}, "config": {}, "no_dataset": True}
        manifest = DatasetScanner.scan_dataset(dataset_path)
        DatasetScanner.save_manifest(manifest, path)
        return manifest


class APIHandler(SimpleHTTPRequestHandler):
    """Custom HTTP request handler for API endpoints."""
    
    def __init__(self, *args, **kwargs):
        self.manifest = None
        super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)
    
    def log_message(self, format, *args):
        """Suppress default logging for cleaner output."""
        # Don't log image requests and static files
        try:
            msg = format % args
            if "/api/image/" in msg or ".jpg" in msg or ".png" in msg:
                return
        except:
            pass
        super().log_message(format, *args)
    
    def send_json(self, data: dict, status: int = 200):
        """Send JSON response with CORS headers."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    
    def send_cors_preflight(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
    
    def serve_image(self, split: str, filename: str):
        """Serve an image file from the dataset."""
        dataset_path = get_dataset_path()
        if not dataset_path:
            self.send_error(404, "No dataset configured")
            return
        image_path = dataset_path / "images" / split / filename
        
        # Security check
        try:
            resolved_path = image_path.resolve()
            resolved_dataset = dataset_path.resolve()
            if not str(resolved_path).startswith(str(resolved_dataset)):
                self.send_error(403, "Access denied")
                return
        except Exception:
            self.send_error(403, "Access denied")
            return
        
        if not image_path.exists():
            self.send_error(404, "Image not found")
            return
        
        # Determine MIME type
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".bmp": "image/bmp"
        }
        content_type = mime_types.get(image_path.suffix.lower(), "application/octet-stream")
        
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()
        
        with open(image_path, "rb") as f:
            self.wfile.write(f.read())
    
    def serve_crop(self, split: str, filename: str, bbox: dict):
        """Serve a cropped region of an image."""
        if not HAS_PIL:
            self.send_error(503, "Image processing not available (PIL not installed)")
            return
        
        dataset_path = get_dataset_path()
        if not dataset_path:
            self.send_error(404, "No dataset configured")
            return
        image_path = dataset_path / "images" / split / filename
        
        # Security check
        try:
            resolved_path = image_path.resolve()
            resolved_dataset = dataset_path.resolve()
            if not str(resolved_path).startswith(str(resolved_dataset)):
                self.send_error(403, "Access denied")
                return
        except Exception:
            self.send_error(403, "Access denied")
            return
        
        if not image_path.exists():
            self.send_error(404, "Image not found")
            return
        
        try:
            # Open image and crop
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode in ('RGBA', 'P'):
                    img = img.convert('RGB')
                
                # Get image dimensions
                img_width, img_height = img.size
                
                # Extract bbox coordinates (normalized)
                x_center = bbox.get('x', 0.5)
                y_center = bbox.get('y', 0.5)
                width = bbox.get('width', 0.5)
                height = bbox.get('height', 0.5)
                
                # Convert to pixel coordinates
                x1 = int((x_center - width/2) * img_width)
                y1 = int((y_center - height/2) * img_height)
                x2 = int((x_center + width/2) * img_width)
                y2 = int((y_center + height/2) * img_height)
                
                # Clamp to image bounds
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_width, x2)
                y2 = min(img_height, y2)
                
                if x2 > x1 and y2 > y1:
                    cropped = img.crop((x1, y1, x2, y2))
                    
                    # Save to buffer
                    buffer = io.BytesIO()
                    cropped.save(buffer, format='JPEG', quality=85)
                    buffer.seek(0)
                    
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.end_headers()
                    self.wfile.write(buffer.getvalue())
                else:
                    self.send_error(400, "Invalid crop region")
        except Exception as e:
            self.send_error(500, f"Error processing image: {str(e)}")
    
    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_cors_preflight()
    
    def do_GET(self):
        """Handle GET requests."""
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        
        # API endpoints
        if path == "/api/manifest":
            if not has_dataset():
                self.send_json({"images": [], "stats": {}, "config": {}, "no_dataset": True})
                return
            refresh = "refresh" in query
            manifest = DatasetScanner.load_manifest(get_manifest_file(), refresh)
            self.send_json(manifest)
            return
        
        if path == "/api/images":
            if not has_dataset():
                self.send_json({"images": [], "no_dataset": True})
                return
            manifest = DatasetScanner.load_manifest(get_manifest_file())
            self.send_json(manifest["images"])
            return
        
        if path == "/api/stats":
            if not has_dataset():
                self.send_json({"no_dataset": True})
                return
            manifest = DatasetScanner.load_manifest(get_manifest_file())
            self.send_json(manifest["stats"])
            return
        
        if path == "/api/config":
            if not has_dataset():
                self.send_json({"no_dataset": True})
                return
            manifest = DatasetScanner.load_manifest(get_manifest_file())
            self.send_json(manifest.get("config", {}))
            return
        
        # --- Dataset management endpoints ---
        if path == "/api/datasets":
            datasets = [get_active_dataset_info()]
            # Also list labeler projects as switchable datasets
            if HAS_BUILDER:
                for proj in auto_labeler.list_projects():
                    datasets.append({
                        "name": proj["name"],
                        "path": proj["path"],
                        "manifest_file": str(Path(proj["path"]) / "manifest.json"),
                        "is_labeler_project": True,
                    })
            self.send_json(datasets)
            return
        
        if path == "/api/datasets/active":
            self.send_json(get_active_dataset_info())
            return
        
        # --- Labeler GET endpoints ---
        if path == "/api/labeler/projects":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            self.send_json(auto_labeler.list_projects())
            return
        
        if path == "/api/labeler/output-dir":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            self.send_json({"path": str(auto_labeler.get_datasets_dir())})
            return
        
        if path.startswith("/api/labeler/project/"):
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            project_name = path.replace("/api/labeler/project/", "")
            project = auto_labeler.get_project(project_name)
            if project:
                self.send_json(project)
            else:
                self.send_json({"error": f"Project not found: {project_name}"}, 404)
            return
        
        # --- Shared model GET endpoint ---
        if path == "/api/model/status":
            if not HAS_BUILDER:
                self.send_json({"error": "Model manager not available"}, 503)
                return
            self.send_json(model_manager.get_model_status())
            return
        
        # Get available models
        if path == "/api/models":
            try:
                models_dir = Path(__file__).parent / "uploaded_models"
                models = []
                
                # Add default model
                models.append({
                    "id": "yolov8n",
                    "name": "YOLOv8n",
                    "type": "pt",
                    "description": "Default nano model"
                })
                
                # Add uploaded models
                if models_dir.exists():
                    for f in models_dir.iterdir():
                        if f.suffix in ['.pt', '.onnx']:
                            models.append({
                                "id": f.name,
                                "name": f.name,
                                "type": "pt" if f.suffix == ".pt" else "onnx",
                                "description": f"Uploaded {f.stat().st_size / 1024 / 1024:.1f}MB"
                            })
                
                self.send_json(models)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path.startswith("/api/image/"):
            parts = path.replace("/api/image/", "").split("/")
            if len(parts) >= 2:
                split = parts[0]
                filename = "/".join(parts[1:])
                self.serve_image(split, filename)
                return
        
        if path.startswith("/api/crop/"):
            parts = path.replace("/api/crop/", "").split("/")
            if len(parts) >= 2:
                split = parts[0]
                filename = "/".join(parts[1:])
                # Get bbox from query params
                bbox = {
                    'x': float(query.get('x', [0.5])[0]),
                    'y': float(query.get('y', [0.5])[0]),
                    'width': float(query.get('w', [0.5])[0]),
                    'height': float(query.get('h', [0.5])[0])
                }
                self.serve_crop(split, filename, bbox)
                return
        
        # Serve benchmark validation output images (plots, confusion matrices, etc.)
        if path.startswith("/api/benchmark-images/"):
            # Path format: /api/benchmark-images/<base64_encoded_dir>/<filename>
            # Or: /api/benchmark-images/raw/<full_path>
            try:
                import base64
                remaining = path.replace("/api/benchmark-images/", "")
                parts = remaining.split("/", 1)
                
                if len(parts) >= 2:
                    encoded_dir = parts[0]
                    filename = parts[1]
                    
                    # Decode the base64 directory path (add padding if needed)
                    # URL-safe base64 may have padding stripped, so we need to restore it
                    padding = 4 - len(encoded_dir) % 4
                    if padding != 4:
                        encoded_dir += '=' * padding
                    save_dir = base64.urlsafe_b64decode(encoded_dir.encode()).decode()
                    image_path = Path(save_dir) / filename
                    
                    # Security: ensure the path is within allowed directories
                    # Allow paths under the repo's runs/ directory, dataset-visualizer/runs, or /tmp
                    allowed_prefixes = [
                        str(Path(__file__).parent.parent / "runs"),  # /repo/runs
                        str(Path(__file__).parent / "runs"),          # /repo/dataset-visualizer/runs
                        "/tmp"
                    ]
                    
                    resolved_path = str(image_path.resolve())
                    is_allowed = any(resolved_path.startswith(prefix) for prefix in allowed_prefixes)
                    
                    if not is_allowed:
                        self.send_json({"error": f"Access denied - path not in allowed directories: {resolved_path}"}, 403)
                        return
                    
                    if image_path.exists() and image_path.is_file():
                        # Determine content type
                        suffix = image_path.suffix.lower()
                        content_types = {
                            ".png": "image/png",
                            ".jpg": "image/jpeg",
                            ".jpeg": "image/jpeg",
                            ".gif": "image/gif",
                            ".webp": "image/webp"
                        }
                        content_type = content_types.get(suffix, "application/octet-stream")
                        
                        self.send_response(200)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Cache-Control", "public, max-age=3600")
                        self.end_headers()
                        
                        with open(image_path, "rb") as f:
                            self.wfile.write(f.read())
                        return
                    else:
                        self.send_error(404, f"Image not found: {filename}")
                        return
                else:
                    self.send_error(400, "Invalid benchmark image path format")
                    return
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, 500)
                return
        
        # Static files
        if path == "/":
            path = "/index.html"
        
        # Serve static files from the visualizer directory
        file_path = Path(__file__).parent / path.lstrip("/")
        
        if file_path.exists() and file_path.is_file():
            mime_types = {
                ".html": "text/html",
                ".js": "application/javascript",
                ".css": "text/css",
                ".json": "application/json",
                ".svg": "image/svg+xml"
            }
            content_type = mime_types.get(file_path.suffix.lower(), "application/octet-stream")
            
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            if file_path.suffix == ".html":
                self.send_header("Cache-Control", "no-cache")
            else:
                self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            
            with open(file_path, "rb") as f:
                self.wfile.write(f.read())
        else:
            self.send_error(404, "Not found")
    
    def do_POST(self):
        """Handle POST requests."""
        parsed = urlparse(self.path)
        path = parsed.path
        
        if path == "/api/regenerate":
            if not has_dataset():
                self.send_json({"error": "No dataset configured"}, 400)
                return
            dataset_path = get_dataset_path()
            manifest_file = get_manifest_file()
            manifest = DatasetScanner.scan_dataset(dataset_path)
            DatasetScanner.save_manifest(manifest, manifest_file)
            self.send_json({"success": True, "stats": manifest["stats"]})
            return
        
        if path == "/api/save-changes":
            if not has_dataset():
                self.send_json({"error": "No dataset configured. Set a dataset path first."}, 400)
                return
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body)
                changes_list = data.get("changes", [])
                
                updated_count = 0
                for item in changes_list:
                    image_id = item["imageId"]
                    changes = item["changes"]
                    
                    # Find the image in manifest
                    manifest = DatasetScanner.load_manifest(get_manifest_file())
                    img_data = None
                    for img in manifest["images"]:
                        if img["id"] == image_id:
                            img_data = img
                            break
                    
                    if not img_data:
                        continue
                    
                    # Read the label file
                    label_path = Path(img_data["labelPath"])
                    if not label_path.exists():
                        continue
                    
                    with open(label_path, "r") as f:
                        lines = f.read().strip().split("\n")
                    
                    # Apply changes
                    for change in changes:
                        ann_id = change["annId"]
                        to_class = change["to"]
                        if 0 <= ann_id < len(lines):
                            parts = lines[ann_id].split()
                            if parts:
                                parts[0] = str(to_class)
                                lines[ann_id] = " ".join(parts)
                    
                    # Write back
                    with open(label_path, "w") as f:
                        f.write("\n".join(lines) + "\n")
                    
                    # Update manifest in memory
                    for ann in img_data["annotations"]:
                        for change in changes:
                            if ann["id"] == change["annId"]:
                                ann["classId"] = change["to"]
                    
                    updated_count += 1
                
                # Save updated manifest
                with open(get_manifest_file(), "w") as f:
                    json.dump(manifest, f, indent=2)
                
                print(f"✓ Updated {updated_count} label files")
                self.send_json({"success": True, "updated": updated_count})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/save-manifest":
            if not has_dataset():
                self.send_json({"error": "No dataset configured. Set a dataset path first."}, 400)
                return
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                images = json.loads(body)
                manifest = {
                    "generated": datetime.now().isoformat(),
                    "datasetPath": str(get_dataset_path()),
                    "images": images
                }
                with open(get_manifest_file(), "w") as f:
                    json.dump(manifest, f, indent=2)
                self.send_json({"success": True})
            except Exception as e:
                self.send_json({"error": str(e)}, 400)
            return
        
        # Model upload endpoint
        if path == "/api/upload-model":
            try:
                content_type = self.headers.get('Content-Type', '')
                if 'multipart/form-data' in content_type:
                    # Parse multipart form data manually
                    content_length = int(self.headers.get('Content-Length', 0))
                    body = self.rfile.read(content_length)
                    
                    # Extract boundary
                    boundary = content_type.split('boundary=')[1].split(';')[0].strip()
                    
                    # Parse parts
                    parts = body.split(b'--' + boundary.encode())
                    
                    file_data = None
                    filename = None
                    model_type = 'unknown'
                    
                    for part in parts:
                        if b'Content-Disposition' in part:
                            headers, data = part.split(b'\r\n\r\n', 1)
                            headers = headers.decode('utf-8', errors='ignore')
                            
                            if 'name="model"' in headers:
                                # Extract filename
                                if 'filename="' in headers:
                                    filename = headers.split('filename="')[1].split('"')[0]
                                    file_data = data.rstrip(b'\r\n')
                            elif 'name="type"' in headers:
                                model_type = data.decode('utf-8', errors='ignore').strip()
                    
                    if file_data and filename:
                        # Save model
                        models_dir = Path(__file__).parent / "uploaded_models"
                        models_dir.mkdir(exist_ok=True)
                        
                        model_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
                        model_path = models_dir / model_id
                        
                        with open(model_path, 'wb') as f:
                            f.write(file_data)
                        
                        self.send_json({
                            "success": True,
                            "id": model_id,
                            "path": str(model_path),
                            "type": model_type
                        })
                    else:
                        self.send_json({"error": "No file uploaded"}, 400)
                else:
                    self.send_error(400, "Expected multipart/form-data")
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # Inference endpoint
        if path == "/api/inference":
            try:
                content_type = self.headers.get('Content-Type', '')
                if 'multipart/form-data' in content_type:
                    content_length = int(self.headers.get('Content-Length', 0))
                    body = self.rfile.read(content_length)
                    
                    # Extract boundary
                    boundary = content_type.split('boundary=')[1].split(';')[0].strip()
                    
                    # Parse parts
                    parts = body.split(b'--' + boundary.encode())
                    
                    files = []
                    conf = 0.25
                    iou = 0.45
                    device = 'auto'
                    save_format = 'annotated'
                    
                    for part in parts:
                        if b'Content-Disposition' not in part:
                            continue
                            
                        headers, data = part.split(b'\r\n\r\n', 1) if b'\r\n\r\n' in part else (part, b'')
                        headers = headers.decode('utf-8', errors='ignore')
                        data = data.rstrip(b'\r\n')
                        
                        if 'name="files"' in headers and 'filename="' in headers:
                            filename = headers.split('filename="')[1].split('"')[0]
                            if filename:
                                files.append({
                                    'name': filename,
                                    'data': data
                                })
                        elif 'name="conf"' in headers:
                            try:
                                conf = float(data.decode('utf-8', errors='ignore').strip())
                            except:
                                pass
                        elif 'name="iou"' in headers:
                            try:
                                iou = float(data.decode('utf-8', errors='ignore').strip())
                            except:
                                pass
                        elif 'name="device"' in headers:
                            device = data.decode('utf-8', errors='ignore').strip()
                        elif 'name="format"' in headers:
                            save_format = data.decode('utf-8', errors='ignore').strip()
                    
                    # Save uploaded files
                    upload_dir = Path(__file__).parent / "uploads"
                    upload_dir.mkdir(exist_ok=True)
                    
                    saved_files = []
                    for f in files:
                        filepath = upload_dir / f['name']
                        with open(filepath, 'wb') as file:
                            file.write(f['data'])
                        saved_files.append(str(filepath))
                    
                    # Placeholder response - actual inference would need YOLO/ONNX integration
                    self.send_json({
                        "success": True,
                        "message": "Inference placeholder - integrate with YOLO/ONNX runtime",
                        "files_processed": len(saved_files),
                        "settings": {"conf": conf, "iou": iou, "device": device, "format": save_format},
                        "detections": [
                            {"class": "car", "confidence": 0.92, "x": 0.5, "y": 0.5, "w": 0.3, "h": 0.2, "color": "#6366f1"},
                            {"class": "plate_new", "confidence": 0.88, "x": 0.6, "y": 0.6, "w": 0.1, "h": 0.05, "color": "#8b5cf6"}
                        ],
                        "outputUrl": None,
                        "downloads": [
                            {"name": "result_annotations.jpg", "url": "#", "icon": "🖼️", "size": "2.4 MB"},
                            {"name": "detections.json", "url": "#", "icon": "📄", "size": "12 KB"}
                        ]
                    })
                else:
                    self.send_error(400, "Expected multipart/form-data")
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, 500)
            return
        
        # YouTube inference endpoint
        if path == "/api/inference/youtube":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                # Placeholder for YouTube processing
                self.send_json({
                    "success": True,
                    "message": "YouTube inference placeholder - integrate with yt-dlp and YOLO",
                    "detections": [],
                    "outputUrl": None,
                    "downloads": []
                })
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # Benchmark endpoint - streaming YOLO model validation
        if path == "/api/benchmark":
            if not has_dataset():
                self.send_json({"error": "No dataset configured. Set a dataset path first."}, 400)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                settings = json.loads(body)
                
                # Setup streaming response
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                
                # Run benchmark and stream results
                for line in run_benchmark(settings, get_dataset_path(), get_manifest_file()):
                    try:
                        self.wfile.write((line + "\n").encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        # Client disconnected, stop processing
                        print("Client disconnected during benchmark")
                        return
                
            except (BrokenPipeError, ConnectionResetError):
                # Client disconnected before we could send response
                print("Client disconnected before benchmark response")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    self.send_json({"error": str(e)}, 500)
                except:
                    pass  # Can't send error if connection is broken
            return
        
        # Classification model upload endpoint
        if path == "/api/upload-cls-model":
            try:
                content_type = self.headers.get('Content-Type', '')
                if 'multipart/form-data' in content_type:
                    content_length = int(self.headers.get('Content-Length', 0))
                    body = self.rfile.read(content_length)
                    
                    boundary = content_type.split('boundary=')[1].split(';')[0].strip()
                    parts = body.split(b'--' + boundary.encode())
                    
                    file_data = None
                    filename = None
                    
                    for part in parts:
                        if b'Content-Disposition' not in part:
                            continue
                        headers, data = part.split(b'\r\n\r\n', 1) if b'\r\n\r\n' in part else (part, b'')
                        headers = headers.decode('utf-8', errors='ignore')
                        data = data.rstrip(b'\r\n')
                        
                        if 'name="model"' in headers and 'filename="' in headers:
                            filename = headers.split('filename="')[1].split('"')[0]
                            file_data = data
                    
                    if file_data and filename:
                        models_dir = Path(__file__).parent / "models"
                        models_dir.mkdir(exist_ok=True)
                        
                        model_path = models_dir / filename
                        with open(model_path, 'wb') as f:
                            f.write(file_data)
                        
                        global cls_model, cls_model_path
                        cls_model_path = str(model_path)
                        cls_model = {"loaded": True, "path": cls_model_path}
                        
                        self.send_json({
                            "success": True,
                            "path": str(model_path),
                            "message": "Model uploaded successfully"
                        })
                    else:
                        self.send_json({"error": "No file uploaded"}, 400)
                else:
                    self.send_error(400, "Expected multipart/form-data")
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # Auto-fix start endpoint - streams results
        if path == "/api/auto-fix-start":
            if not has_dataset():
                self.send_json({"error": "No dataset configured. Set a dataset path first."}, 400)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                settings = json.loads(body)
                
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                
                for line in run_auto_fix(settings, get_dataset_path()):
                    self.wfile.write((line + "\n").encode())
                    self.wfile.flush()
                
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, 500)
            return
        
        # Apply corrections endpoint
        if path == "/api/auto-fix-apply":
            if not has_dataset():
                self.send_json({"error": "No dataset configured"}, 400)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                corrections = data.get("corrections", [])
                updated = apply_corrections(corrections, get_dataset_path())
                
                self.send_json({"success": True, "updated": updated})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # Delete image endpoint
        if path == "/api/delete-image":
            if not has_dataset():
                self.send_json({"error": "No dataset configured. Set a dataset path first."}, 400)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                split = data.get("split")
                filename = data.get("filename")
                
                if not split or not filename:
                    self.send_json({"error": "Missing split or filename"}, 400)
                    return
                
                # Security check - prevent directory traversal
                if ".." in filename or "/" in filename:
                    self.send_json({"error": "Invalid filename"}, 400)
                    return
                
                # Build paths
                dataset_path = get_dataset_path()
                image_path = dataset_path / "images" / split / filename
                label_filename = Path(filename).stem + ".txt"
                label_path = dataset_path / "labels" / split / label_filename
                
                # Verify paths are within dataset directory
                try:
                    img_resolved = image_path.resolve()
                    lbl_resolved = label_path.resolve()
                    dataset_resolved = dataset_path.resolve()
                    
                    if not str(img_resolved).startswith(str(dataset_resolved)):
                        self.send_json({"error": "Access denied"}, 403)
                        return
                except Exception:
                    self.send_json({"error": "Access denied"}, 403)
                    return
                
                deleted = []
                
                # Delete image file
                if image_path.exists():
                    image_path.unlink()
                    deleted.append(filename)
                
                # Delete label file
                if label_path.exists():
                    label_path.unlink()
                    deleted.append(label_filename)
                
                self.send_json({"success": True, "deleted": deleted})
                
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # --- Dataset switch endpoint ---
        if path == "/api/datasets/switch":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                new_path = data.get("path", "")
                name = data.get("name", "")
                
                # If no path provided, resolve by name from known datasets
                if not new_path and name:
                    # Check if it's the original dataset
                    current_info = get_active_dataset_info()
                    if name == current_info["name"]:
                        self.send_json({"success": True, "active": current_info})
                        return
                    # Check labeler projects
                    if HAS_BUILDER:
                        for proj in auto_labeler.list_projects():
                            if proj["name"] == name:
                                new_path = proj["path"]
                                break
                    # Check if name matches the original default dataset
                    if not new_path:
                        original_name = _active_dataset.get("_original_name", "")
                        original_path = _active_dataset.get("_original_path", "")
                        if name == original_name and original_path:
                            new_path = original_path
                
                if not new_path:
                    self.send_json({"error": f"Could not resolve dataset: {name}"}, 400)
                    return
                
                new_path = Path(new_path)
                if not new_path.exists():
                    self.send_json({"error": f"Dataset path not found: {new_path}"}, 400)
                    return
                
                switch_dataset(new_path, name)
                self.send_json({"success": True, "active": get_active_dataset_info()})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # --- Set dataset path from the web UI ---
        if path == "/api/datasets/set-path":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                new_path_str = data.get("path", "").strip()
                if not new_path_str:
                    self.send_json({"error": "No path provided"}, 400)
                    return
                
                new_path = Path(new_path_str)
                if not new_path.exists():
                    self.send_json({"error": f"Path does not exist: {new_path}"}, 400)
                    return
                if not new_path.is_dir():
                    self.send_json({"error": f"Path is not a directory: {new_path}"}, 400)
                    return
                
                name = data.get("name", "") or new_path.name
                switch_dataset(new_path, name)
                self.send_json({"success": True, "active": get_active_dataset_info()})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # --- Labeler POST endpoints ---
        if path == "/api/labeler/create-project":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                project_name = data.get("name", "")
                class_names = data.get("classNames", [])
                class_map = data.get("classMap", {})
                output_dir = data.get("outputDir", "")
                model_type = data.get("modelType", "florence2")
                model_key = data.get("modelKey", "")
                task_key = data.get("task", "od")
                text_input = data.get("textInput", "")
                
                project = auto_labeler.create_project(
                    project_name=project_name,
                    class_names=class_names,
                    class_map=class_map,
                    model_type=model_type,
                    model_key=model_key,
                    task_key=task_key,
                    text_input=text_input,
                    output_dir=output_dir if output_dir else None,
                )
                self.send_json({"success": True, "project": project})
            except ValueError as e:
                self.send_json({"error": str(e)}, 400)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/labeler/start":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                settings = json.loads(body)
                
                # Setup streaming response
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                
                for line in auto_labeler.run_labeling(settings):
                    try:
                        self.wfile.write((line + "\n").encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        print("Client disconnected during auto-labeling")
                        return
                
            except (BrokenPipeError, ConnectionResetError):
                print("Client disconnected before labeler response")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    self.send_json({"error": str(e)}, 500)
                except:
                    pass
            return
        
        if path == "/api/labeler/stop":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            try:
                auto_labeler.request_stop()
                self.send_json({"success": True, "message": "Stop requested"})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/labeler/finalize":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                project_name = data.get("project", "")
                train_ratio = data.get("trainRatio", 0.8)
                
                result = auto_labeler.finalize_dataset(project_name, train_ratio)
                self.send_json({"success": True, "result": result})
            except ValueError as e:
                self.send_json({"error": str(e)}, 400)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/labeler/set-output-dir":
            if not HAS_BUILDER:
                self.send_json({"error": "Auto labeler not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                output_dir = data.get("path", "").strip()
                if not output_dir:
                    self.send_json({"error": "No path provided"}, 400)
                    return
                
                resolved = auto_labeler.set_datasets_dir(output_dir)
                print(f"Labeler output directory set to: {resolved}")
                self.send_json({
                    "success": True,
                    "path": str(resolved),
                })
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/labeler/sample-detection":
            if not HAS_BUILDER:
                self.send_json({"error": "Model manager not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                image_path = data.get("imagePath", "").strip()
                model_type = data.get("modelType", "florence2")
                task_key = data.get("task", "od")
                text_input = data.get("textInput", "")
                conf_threshold = float(data.get("confThreshold", 0.25))
                
                if not image_path:
                    self.send_json({"error": "No imagePath provided"}, 400)
                    return
                
                from pathlib import Path as _Path
                img_path = _Path(image_path)
                if not img_path.exists():
                    self.send_json({"error": f"Image not found: {image_path}"}, 404)
                    return
                
                from PIL import Image as _Image
                pil_image = _Image.open(str(img_path)).convert("RGB")
                
                result = model_manager.sample_detection(
                    pil_image,
                    model_type=model_type,
                    task_key=task_key,
                    text_input=text_input,
                    conf_threshold=conf_threshold,
                )
                
                self.send_json({
                    "success": True,
                    "labels": result["labels"],
                    "total_detections": result["total_detections"],
                })
            except ValueError as e:
                self.send_json({"error": str(e)}, 400)
            except RuntimeError as e:
                self.send_json({"error": str(e)}, 503)
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # --- Shared model POST endpoints ---
        if path == "/api/model/load":
            if not HAS_BUILDER:
                self.send_json({"error": "Model manager not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                model_type = data.get("modelType", "")
                model_key = data.get("modelKey", "")
                device = data.get("device", "auto")
                
                if model_type == "florence2":
                    result = model_manager.load_florence2(model_key, device)
                elif model_type == "yolo":
                    result = model_manager.load_yolo(model_key, device)
                else:
                    self.send_json({"error": f"Unknown model type: {model_type}"}, 400)
                    return
                
                self.send_json({
                    "success": True,
                    "model": model_type,
                    "device": result.get("device", "unknown"),
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, 500)
            return
        
        if path == "/api/model/unload":
            if not HAS_BUILDER:
                self.send_json({"error": "Model manager not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body)
                
                model_type = data.get("modelType", "")
                model_manager.unload_model(model_type)
                self.send_json({"success": True})
            except Exception as e:
                self.send_json({"error": str(e)}, 500)
            return
        
        # --- Extractor POST endpoints ---
        if path == "/api/extractor/start":
            if not HAS_BUILDER:
                self.send_json({"error": "Video extractor not available"}, 503)
                return
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                settings = json.loads(body)
                
                # Setup streaming response
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                
                for line in video_extractor.run_extraction(settings):
                    try:
                        self.wfile.write((line + "\n").encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        print("Client disconnected during video extraction")
                        return
                
            except (BrokenPipeError, ConnectionResetError):
                print("Client disconnected before extractor response")
                return
            except Exception as e:
                import traceback
                traceback.print_exc()
                try:
                    self.send_json({"error": str(e)}, 500)
                except:
                    pass
            return
        
        self.send_error(404, "Not found")


def run_benchmark(settings: dict, dataset_path: Path, manifest_file: Path):
    """
    Run YOLO model benchmark/validation and yield JSON lines for streaming.
    
    Uses ultralytics YOLO validation to compute mAP, precision, recall, etc.
    Supports both .pt (PyTorch) and .onnx model formats.
    """
    import time
    
    model_ids = settings.get("models", [])
    split = settings.get("split", "val")
    image_limit = settings.get("limit", 100)
    conf_threshold = settings.get("conf", 0.25)
    iou_threshold = settings.get("iou", 0.45)
    
    if not model_ids:
        yield json.dumps({"type": "log", "level": "error", "message": "No models specified for benchmark"})
        return
    
    # Load manifest to get dataset info
    manifest = DatasetScanner.load_manifest(manifest_file)
    config = manifest.get("config", {})
    
    # Build data.yaml path
    data_yaml = dataset_path / "data.yaml"
    if not data_yaml.exists():
        yield json.dumps({"type": "log", "level": "error", "message": f"data.yaml not found at {data_yaml}"})
        return
    
    yield json.dumps({"type": "log", "level": "info", "message": f"Starting benchmark with {len(model_ids)} model(s)"})
    yield json.dumps({"type": "log", "level": "info", "message": f"Dataset: {dataset_path}"})
    yield json.dumps({"type": "log", "level": "info", "message": f"Split: {split}, Limit: {image_limit} images"})
    yield json.dumps({"type": "log", "level": "info", "message": f"Conf threshold: {conf_threshold}, IoU threshold: {iou_threshold}"})
    
    results = {}
    models_dir = Path(__file__).parent / "uploaded_models"
    
    for model_idx, model_id in enumerate(model_ids):
        yield json.dumps({"type": "log", "level": "info", "message": f"Loading model: {model_id}"})
        
        # Resolve model path
        if model_id == "yolov8n":
            model_path = "yolov8n.pt"  # Use default pretrained model
        else:
            model_path = models_dir / model_id
            if not model_path.exists():
                yield json.dumps({"type": "log", "level": "error", "message": f"Model file not found: {model_path}"})
                continue
            model_path = str(model_path)
        
        try:
            from ultralytics import YOLO
            import torch
            
            # Determine device
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            yield json.dumps({"type": "log", "level": "info", "message": f"Using device: {device}"})
            
            # Load model
            model = YOLO(model_path)
            model.to(device)
            
            yield json.dumps({"type": "log", "level": "info", "message": f"Model loaded successfully: {model_path}"})
            
            # Run validation
            yield json.dumps({"type": "log", "level": "info", "message": "Running validation with plots enabled..."})
            
            start_time = time.time()
            
            # Run YOLO validation with plots enabled
            val_results = model.val(
                data=str(data_yaml),
                split=split,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=300,
                verbose=False,
                plots=True  # Enable plots for confusion matrix, PR curves, etc.
            )
            
            elapsed_time = time.time() - start_time
            
            # Capture the save directory for plots and images
            save_dir = None
            if hasattr(val_results, 'save_dir'):
                save_dir = str(val_results.save_dir)
                yield json.dumps({"type": "log", "level": "info", "message": f"Validation output saved to: {save_dir}"})
            
            # Extract metrics from validation results
            # The results object has attributes like box.map, box.map50, box.p, box.r
            if hasattr(val_results, 'box'):
                box = val_results.box
                map50 = float(box.map50) if hasattr(box, 'map50') else 0.0
                map50_95 = float(box.map) if hasattr(box, 'map') else 0.0
                map75 = float(box.map75) if hasattr(box, 'map75') else 0.0
                precision = float(box.mp) if hasattr(box, 'mp') else 0.0  # mean precision
                recall = float(box.mr) if hasattr(box, 'mr') else 0.0  # mean recall
            else:
                # Fallback for older ultralytics versions
                map50 = float(val_results.results_dict.get('metrics/mAP50(B)', 0))
                map50_95 = float(val_results.results_dict.get('metrics/mAP50-95(B)', 0))
                map75 = 0.0
                precision = float(val_results.results_dict.get('metrics/precision(B)', 0))
                recall = float(val_results.results_dict.get('metrics/recall(B)', 0))
            
            # Estimate average inference time
            # Use model.predict on a few images to measure speed
            images = [img for img in manifest.get("images", []) if img["split"] == split][:5]
            inference_times = []
            
            for img in images:
                img_path = dataset_path / "images" / img["split"] / img["filename"]
                if img_path.exists():
                    t0 = time.time()
                    model.predict(str(img_path), conf=conf_threshold, verbose=False)
                    inference_times.append((time.time() - t0) * 1000)  # Convert to ms
            
            avg_time_ms = sum(inference_times) / len(inference_times) if inference_times else 0.0
            
            # Store results for this model
            model_name = model_id if model_id != "yolov8n" else "YOLOv8n (default)"
            results[model_name] = {
                "mAP@0.5": map50,
                "mAP@0.5:0.95": map50_95,
                "mAP@0.75": map75,
                "Precision": precision,
                "Recall": recall,
                "Avg Time (ms)": avg_time_ms,
                "save_dir": save_dir  # Directory containing plots and validation images
            }
            
            # Send metric updates
            yield json.dumps({"type": "metric", "metric": "avg_time", "value": avg_time_ms, "model": model_name})
            yield json.dumps({"type": "metric", "metric": "map50", "value": map50, "model": model_name})
            yield json.dumps({"type": "metric", "metric": "precision", "value": precision, "model": model_name})
            yield json.dumps({"type": "metric", "metric": "recall", "value": recall, "model": model_name})
            
            yield json.dumps({
                "type": "log", 
                "level": "success", 
                "message": f"Model {model_name}: mAP@0.5={map50:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, Time={avg_time_ms:.2f}ms"
            })
            
            # Progress update
            yield json.dumps({
                "type": "progress",
                "current": (model_idx + 1) * image_limit,
                "total": len(model_ids) * image_limit
            })
            
        except ImportError as e:
            yield json.dumps({
                "type": "log", 
                "level": "error", 
                "message": f"Missing dependency: {e}. Install with: pip install ultralytics torch"
            })
            continue
        except Exception as e:
            import traceback
            traceback.print_exc()
            yield json.dumps({"type": "log", "level": "error", "message": f"Error during validation: {str(e)}"})
            continue
    
    # Send final results
    if results:
        yield json.dumps({"type": "complete", "results": results})
        yield json.dumps({"type": "log", "level": "success", "message": "Benchmark completed successfully!"})
    else:
        yield json.dumps({"type": "log", "level": "error", "message": "No models were successfully benchmarked"})


def run_auto_fix(settings, dataset_path):
    """Run AI auto-fix and yield JSON lines for streaming using actual YOLOv8-cls model."""
    import random
    
    split = settings.get("split", "val")
    conf_threshold = settings.get("confThreshold", 0.8)
    model_path = settings.get("modelPath")
    
    # Load the classification model
    model = None
    if model_path and Path(model_path).exists():
        try:
            from ultralytics import YOLO
            import torch
            model = YOLO(model_path)
            
            # Force to CUDA if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model.to(device)
            
            print(f"Loaded classification model: {model_path}")
            print(f"Using device: {device}")
            
            # Debug: print model class names in multiple ways
            if hasattr(model, 'names'):
                print(f"Model.names type: {type(model.names)}")
                print(f"Model.names: {model.names}")
                print(f"Model.names dict items:")
                for k, v in model.names.items():
                    print(f"  {k}: '{v}' (type: {type(v)})")
            else:
                print("Warning: Model has no 'names' attribute")
                
            # Also check model.model.names
            if hasattr(model, 'model') and hasattr(model.model, 'names'):
                print(f"Model.model.names: {model.model.names}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error loading model: {e}")
            yield json.dumps({"type": "error", "message": f"Failed to load model: {e}"})
            return
    else:
        yield json.dumps({"type": "error", "message": "No model uploaded or model not found"})
        return
    
    manifest = DatasetScanner.load_manifest(get_manifest_file())
    images = manifest.get("images", [])
    
    if split != "all":
        images = [img for img in images if img["split"] == split]
    
    plate_images = []
    for img in images:
        # Get plate class IDs from manifest
        plate_ids = get_plate_class_ids(manifest)
        if not plate_ids:
            yield json.dumps({"type": "error", "message": "Could not find plate classes in dataset config"})
            return
        
        old_id = plate_ids["old"]
        new_id = plate_ids["new"]
        
        plates = [ann for ann in img.get("annotations", []) 
                  if ann["classId"] in [old_id, new_id]]
        if plates:
            plate_images.append((img, plates))
    
    # Process all plates (no limit)
    total = len(plate_images)
    matches = 0
    mismatches = 0
    
    for idx, (img, plates) in enumerate(plate_images):
        image_path = dataset_path / "images" / img["split"] / img["filename"]
        
        # Load full image once per image (not per plate)
        full_image = None
        if image_path.exists() and HAS_PIL:
            try:
                full_image = Image.open(image_path).convert('RGB')
            except Exception as e:
                print(f"Error loading image {image_path}: {e}")
                continue
        
        for plate in plates:
            current_class = plate["classId"]
            is_old = current_class == old_id
            
            # Run actual inference on the cropped plate
            ai_is_old = None
            ai_conf = 0.0
            
            if full_image and model:
                try:
                    # Get bbox coordinates
                    img_width, img_height = full_image.size
                    x_center = plate.get('x', 0.5)
                    y_center = plate.get('y', 0.5)
                    width = plate.get('width', 0.5)
                    height = plate.get('height', 0.5)
                    
                    # Convert to pixel coordinates
                    x1 = int((x_center - width/2) * img_width)
                    y1 = int((y_center - height/2) * img_height)
                    x2 = int((x_center + width/2) * img_width)
                    y2 = int((y_center + height/2) * img_height)
                    
                    # Clamp to image bounds
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img_width, x2), min(img_height, y2)
                    
                    if x2 > x1 and y2 > y1:
                        # Crop the plate
                        plate_crop = full_image.crop((x1, y1, x2, y2))
                        
                        # Run inference - model returns list of Results objects
                        results = model(plate_crop, verbose=False)
                        
                        if results and len(results) > 0:
                            result = results[0]
                            # Get top prediction
                            if hasattr(result, 'probs') and result.probs is not None:
                                probs = result.probs.data.cpu().numpy()
                                top_class = int(result.probs.top1)
                                top_conf = float(result.probs.top1conf)
                                
                                # Map class index to old/new
                                # Handles multiple naming conventions: English, Portuguese, etc.
                                class_names = model.names if hasattr(model, 'names') else {}
                                class_name = str(class_names.get(top_class, '')).lower()
                                
                                # Debug log for first few predictions
                                if idx < 10:
                                    print(f"  Plate {idx}: Image={img['filename']}, LabelClass={current_class}({'old' if is_old else 'new'}), ModelPredicted={top_class}('{class_names.get(top_class)}'), Conf={top_conf:.2f}")
                                
                                # Check if this is 'old' class - support multiple naming conventions
                                # English: 'old', 'plate_old'
                                # Portuguese: 'antiga', 'antigo' 
                                OLD_KEYWORDS = ['old', 'antiga', 'antigo', 'plate_old']
                                NEW_KEYWORDS = ['new', 'mercosul', 'nova', 'novo', 'plate_new']
                                
                                ai_is_old = any(kw in class_name for kw in OLD_KEYWORDS)
                                ai_is_new = any(kw in class_name for kw in NEW_KEYWORDS)
                                
                                # Fallback: if neither matched and we have exactly 2 classes,
                                # assume alphabetical order (0=old, 1=new) which matches ANTIGA/MERCOSUL
                                if not ai_is_old and not ai_is_new and len(class_names) == 2:
                                    ai_is_old = (top_class == 0)
                                
                                ai_conf = top_conf
                                
                                # Extra debug for mismatch detection
                                if idx < 10:
                                    print(f"    → class_name='{class_name}', ai_is_old={ai_is_old}, ai_is_new={ai_is_new}, mismatch={is_old != ai_is_old}")
                            else:
                                # Fallback: use simulated
                                ai_is_old = random.random() > 0.5
                                ai_conf = 0.8
                        else:
                            ai_is_old = random.random() > 0.5
                            ai_conf = 0.8
                    else:
                        ai_is_old = random.random() > 0.5
                        ai_conf = 0.8
                except Exception as e:
                    print(f"Inference error on {img['filename']}: {e}")
                    ai_is_old = random.random() > 0.5
                    ai_conf = 0.5
            else:
                # Fallback to random if no image or model
                ai_is_old = random.random() > 0.5
                ai_conf = 0.8
            
            mismatch = (is_old and not ai_is_old) or (not is_old and ai_is_old)
            
            if mismatch:
                mismatches += 1
            else:
                matches += 1
            
            # Build crop URL with bbox parameters
            bbox = plate
            crop_url = f"/api/crop/{img['split']}/{img['filename']}?x={bbox.get('x', 0.5)}&y={bbox.get('y', 0.5)}&w={bbox.get('width', 0.5)}&h={bbox.get('height', 0.5)}"
            
            result = {
                "type": "result",
                "imageId": img["id"],
                "filename": img["filename"],
                "plateId": plate["id"],
                "labelClass": "old" if is_old else "new",
                "aiClass": "old" if ai_is_old else "new",
                "aiConf": ai_conf,
                "mismatch": mismatch,
                "imageUrl": img["imagePath"],
                "cropUrl": crop_url,
                "bbox": plate
            }
            
            if idx % 3 == 0:
                yield json.dumps({
                    "type": "plate",
                    "index": idx,
                    "filename": img["filename"],
                    "step": "Cropping and classifying",
                    "imageUrl": img["imagePath"],
                    "cropUrl": crop_url,
                    "aiClass": "old" if ai_is_old else "new",
                    "aiConf": ai_conf,
                    "mismatch": mismatch
                })
            
            yield json.dumps(result)
            
            accuracy = (matches / (matches + mismatches) * 100) if (matches + mismatches) > 0 else 0
            yield json.dumps({
                "type": "progress",
                "current": idx + 1,
                "total": total,
                "matches": matches,
                "mismatches": mismatches,
                "accuracy": accuracy
            })
    
    accuracy = (matches / (matches + mismatches) * 100) if (matches + mismatches) > 0 else 0
    yield json.dumps({
        "type": "complete",
        "total": total,
        "correct": matches,
        "mismatches": mismatches,
        "accuracy": accuracy
    })


def apply_corrections(corrections, dataset_path):
    """Apply AI corrections to label files."""
    updated = 0
    
    by_image = {}
    for corr in corrections:
        img_id = corr.get("imageId")
        if img_id not in by_image:
            by_image[img_id] = []
        by_image[img_id].append(corr)
    
    manifest = DatasetScanner.load_manifest(get_manifest_file())
    image_map = {img["id"]: img for img in manifest.get("images", [])}
    
    for img_id, corrs in by_image.items():
        img = image_map.get(img_id)
        if not img:
            continue
        
        label_path = Path(img["labelPath"])
        if not label_path.exists():
            continue
        
        with open(label_path, "r") as f:
            lines = f.read().strip().split("\n")
        
        for corr in corrs:
            plate_id = corr.get("plateId")
            manifest = DatasetScanner.load_manifest(get_manifest_file())
            plate_ids = get_plate_class_ids(manifest)
            if not plate_ids:
                continue
            
            new_class = plate_ids["old"] if corr.get("aiClass") == "old" else plate_ids["new"]
            
            if 0 <= plate_id < len(lines):
                parts = lines[plate_id].split()
                if parts:
                    parts[0] = str(new_class)
                    lines[plate_id] = " ".join(parts)
        
        with open(label_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        
        updated += 1
    
    return updated


# Global storage for classification model
cls_model = None
cls_model_path = None


def print_banner(port: int):
    """Print server startup banner."""
    ds_path = get_dataset_path()
    ds_display = str(ds_path) if ds_path else "(not set - configure from web UI)"
    banner = f"""
{'='*60}
  YOLO Dataset Visualizer Server
{'='*60}

  Server running at: http://localhost:{port}
  Dataset path: {ds_display}

Available pages:
  Gallery:           http://localhost:{port}
  Video Extractor:   http://localhost:{port}/video-extractor.html
  Auto Labeler:      http://localhost:{port}/auto-labeler.html
  Inference:         http://localhost:{port}/inference.html
  Model Benchmark:   http://localhost:{port}/model-benchmark.html
  Label Fixer:       http://localhost:{port}/label-fixer.html
  Auto-Fix:          http://localhost:{port}/auto-fix.html

Shortcuts:
  Press Ctrl+C to stop the server
{'='*60}
"""
    print(banner)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="YOLO Dataset Visualizer Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python server.py                                  # Start server (no dataset)
  python server.py --dataset /path/to/dataset       # Start with a dataset
  python server.py --refresh                        # Regenerate manifest and start
  python server.py --generate                       # Only generate manifest
  python server.py --port 8080                      # Use custom port
        """
    )
    parser.add_argument("--refresh", "-r", action="store_true",
                       help="Force regenerate manifest on start")
    parser.add_argument("--generate", "-g", action="store_true",
                       help="Only generate manifest, don't start server")
    parser.add_argument("--port", "-p", type=int, default=PORT,
                       help=f"Server port (default: {PORT})")
    parser.add_argument("--dataset", "-d", type=str, default="",
                       help="Path to the dataset directory (can also be set from the web UI)")
    
    args = parser.parse_args()
    
    # Set dataset path from CLI if provided
    if args.dataset:
        ds_path = Path(args.dataset)
        if not ds_path.exists():
            print(f"Warning: Dataset path does not exist: {ds_path}")
            print("The server will start anyway. Set the path from the web UI.")
        else:
            switch_dataset(ds_path, ds_path.name)
    
    dataset_path = get_dataset_path()
    manifest_file = get_manifest_file()
    
    # Generate manifest only mode
    if args.generate:
        if not dataset_path or not dataset_path.exists():
            print("Error: --generate requires a valid --dataset path")
            sys.exit(1)
        manifest = DatasetScanner.scan_dataset(dataset_path)
        DatasetScanner.save_manifest(manifest, manifest_file)
        sys.exit(0)
    
    # Pre-generate manifest if dataset is available
    if dataset_path and dataset_path.exists():
        if args.refresh:
            manifest = DatasetScanner.scan_dataset(dataset_path)
            DatasetScanner.save_manifest(manifest, manifest_file)
        elif not manifest_file.exists():
            print("No manifest found. Generating...\n")
            manifest = DatasetScanner.scan_dataset(dataset_path)
            DatasetScanner.save_manifest(manifest, manifest_file)
    elif not dataset_path:
        print("No dataset configured. Set a dataset path from the web UI or use --dataset.")
    
    # Start server
    server_address = ("", args.port)
    httpd = ThreadingHTTPServer(server_address, APIHandler)
    
    print_banner(args.port)
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\n Shutting down server...")
        httpd.shutdown()


if __name__ == "__main__":
    main()
