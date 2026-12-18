"""Manage collected drone imagery and YOLOv8 reference datasets."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter

from src.knowledge_base import load_knowledge_base

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
COLLECTED_DIR = DATA_DIR / "collected"
COLLECTED_IMAGES_DIR = COLLECTED_DIR / "images"
COLLECTED_META_PATH = COLLECTED_DIR / "metadata.json"

YOLO_DATASET_DIR = DATA_DIR / "yolo_dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_directories() -> None:
    """Create required storage directories if they do not exist."""
    COLLECTED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (YOLO_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Collected Drone Images
# ---------------------------------------------------------------------------

def load_collected_metadata() -> list[dict[str, Any]]:
    """Load collected drone image metadata and reconcile any manually added images."""
    ensure_directories()
    records: list[dict[str, Any]] = []
    if COLLECTED_META_PATH.exists():
        try:
            with COLLECTED_META_PATH.open("r", encoding="utf-8") as fh:
                records = json.load(fh)
        except json.JSONDecodeError:
            records = []

    known_files = {rec["filename"] for rec in records if "filename" in rec}
    valid_records = [
        rec for rec in records
        if (COLLECTED_IMAGES_DIR / rec.get("filename", "")).exists()
    ]

    # Pick up any image dropped directly into data/collected/images/
    for img_path in sorted(COLLECTED_IMAGES_DIR.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            if img_path.name not in known_files:
                valid_records.append(
                    {
                        "id": uuid.uuid4().hex[:8],
                        "filename": img_path.name,
                        "original_name": img_path.name,
                        "crop": "Auto / Unknown",
                        "plot_id": "Plot-A1",
                        "altitude_m": 15.0,
                        "gps": "",
                        "notes": "Imported from local folder",
                        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "last_detection": None,
                    }
                )

    if len(valid_records) != len(records):
        save_collected_metadata(valid_records)
    return valid_records


def save_collected_metadata(records: list[dict[str, Any]]) -> None:
    """Persist collected drone image metadata."""
    ensure_directories()
    with COLLECTED_META_PATH.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)


def save_collected_image(
    image_bytes: bytes,
    original_name: str,
    crop: str = "Auto / Unknown",
    plot_id: str = "Plot-A1",
    altitude_m: float = 15.0,
    gps: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Save a collected drone/field image and record its metadata."""
    ensure_directories()
    ext = Path(original_name).suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        ext = ".jpg"

    image_id = uuid.uuid4().hex[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in Path(original_name).stem)[:32]
    filename = f"{timestamp}_{image_id}_{safe_stem}{ext}"
    dest = COLLECTED_IMAGES_DIR / filename

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.save(dest)

    record = {
        "id": image_id,
        "filename": filename,
        "original_name": original_name,
        "crop": crop,
        "plot_id": plot_id,
        "altitude_m": float(altitude_m),
        "gps": gps.strip(),
        "notes": notes.strip(),
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "width": img.width,
        "height": img.height,
        "last_detection": None,
    }
    records = load_collected_metadata()
    records.insert(0, record)
    save_collected_metadata(records)
    return record


def update_collected_detection(image_id: str, detection_summary: dict[str, Any]) -> None:
    """Attach the latest detection outcome to a collected image record."""
    records = load_collected_metadata()
    for rec in records:
        if rec["id"] == image_id:
            rec["last_detection"] = detection_summary
            break
    save_collected_metadata(records)


def delete_collected_image(image_id: str) -> bool:
    """Remove a collected image and its metadata record."""
    records = load_collected_metadata()
    kept = []
    removed = False
    for rec in records:
        if rec["id"] == image_id:
            img_path = COLLECTED_IMAGES_DIR / rec["filename"]
            if img_path.exists():
                img_path.unlink()
            removed = True
        else:
            kept.append(rec)
    if removed:
        save_collected_metadata(kept)
    return removed


def get_collected_image_path(record: dict[str, Any]) -> Path:
    """Resolve the absolute file path for a collected image record."""
    return COLLECTED_IMAGES_DIR / record["filename"]


# ---------------------------------------------------------------------------
# YOLOv8 Reference Dataset Management & Starter Samples
# ---------------------------------------------------------------------------

def _draw_starter_sample(class_key: str, variant: int, size: int = 384) -> tuple[Image.Image, list[tuple[float, float, float, float]]]:
    """Generate a synthetic leaf/canopy reference sample and YOLO normalized boxes."""
    seed = int(hashlib.md5(f"{class_key}_{variant}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # Soil / canopy background texture
    bg = np.zeros((size, size, 3), dtype=np.uint8)
    bg[:, :, 0] = rng.integers(38, 62, size=(size, size))
    bg[:, :, 1] = rng.integers(72, 110, size=(size, size))
    bg[:, :, 2] = rng.integers(28, 48, size=(size, size))
    img = Image.fromarray(bg, mode="RGB").filter(ImageFilter.GaussianBlur(radius=1.4))
    draw = ImageDraw.Draw(img)

    # Draw stylized green leaf canopy
    cx = int(size * (0.45 + rng.uniform(-0.08, 0.08)))
    cy = int(size * (0.48 + rng.uniform(-0.08, 0.08)))
    rx = int(size * rng.uniform(0.30, 0.36))
    ry = int(size * rng.uniform(0.26, 0.34))
    leaf_green = (int(rng.integers(45, 72)), int(rng.integers(125, 165)), int(rng.integers(42, 68)))
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=leaf_green, outline=(36, 95, 34), width=3)

    # Leaf veins
    draw.line([cx - rx + 12, cy, cx + rx - 12, cy], fill=(82, 168, 72), width=3)
    for offset in (-rx // 2, 0, rx // 2):
        draw.line([cx + offset, cy, cx + offset + 25, cy - ry // 2], fill=(76, 155, 68), width=2)
        draw.line([cx + offset, cy, cx + offset + 25, cy + ry // 2], fill=(76, 155, 68), width=2)

    boxes: list[tuple[float, float, float, float]] = []
    if class_key == "healthy":
        # Bounding box covers healthy canopy
        boxes.append((cx / size, cy / size, (2 * rx) / size, (2 * ry) / size))
        return img, boxes

    # Pathogen-specific visual lesion patterns
    num_lesions = 3 if variant == 0 else 4
    for _ in range(num_lesions):
        lx = int(cx + rng.uniform(-rx * 0.52, rx * 0.52))
        ly = int(cy + rng.uniform(-ry * 0.48, ry * 0.48))
        if "rust" in class_key:
            lrx, lry = int(rng.integers(10, 18)), int(rng.integers(10, 18))
            draw.ellipse([lx - lrx - 4, ly - lry - 4, lx + lrx + 4, ly + lry + 4], fill=(185, 145, 42))
            draw.ellipse([lx - lrx, ly - lry, lx + lrx, ly + lry], fill=(176, 78, 24))
        elif "late_blight" in class_key:
            lrx, lry = int(rng.integers(22, 36)), int(rng.integers(18, 30))
            draw.ellipse([lx - lrx - 6, ly - lry - 6, lx + lrx + 6, ly + lry + 6], fill=(142, 138, 62))
            draw.ellipse([lx - lrx, ly - lry, lx + lrx, ly + lry], fill=(56, 46, 36))
        elif "blast" in class_key or "northern" in class_key:
            lrx, lry = int(rng.integers(28, 44)), int(rng.integers(10, 16))
            draw.ellipse([lx - lrx - 3, ly - lry - 3, lx + lrx + 3, ly + lry + 3], fill=(138, 72, 38))
            draw.ellipse([lx - lrx, ly - lry, lx + lrx, ly + lry], fill=(188, 176, 148))
        else:
            # Early blight / bacterial spots with yellow halo + concentric dark core
            lrx, lry = int(rng.integers(16, 26)), int(rng.integers(14, 24))
            draw.ellipse([lx - lrx - 6, ly - lry - 6, lx + lrx + 6, ly + lry + 6], fill=(196, 178, 52))
            draw.ellipse([lx - lrx, ly - lry, lx + lrx, ly + lry], fill=(92, 54, 30))
            draw.ellipse([lx - lrx // 2, ly - lry // 2, lx + lrx // 2, ly + lry // 2], fill=(58, 34, 20))

        bw = min(0.95, (2 * (lrx + 8)) / size)
        bh = min(0.95, (2 * (lry + 8)) / size)
        bx = max(bw / 2, min(1 - bw / 2, lx / size))
        by = max(bh / 2, min(1 - bh / 2, ly / size))
        boxes.append((bx, by, bw, bh))

    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    return img, boxes


def ensure_default_yolo_dataset() -> Path:
    """Create a starter YOLOv8 dataset (data.yaml + images + labels) if none exists."""
    ensure_directories()
    data_yaml_path = YOLO_DATASET_DIR / "data.yaml"
    if data_yaml_path.exists():
        return data_yaml_path

    kb = load_knowledge_base()
    class_names = list(kb.keys())
    yaml_payload = {
        "path": str(YOLO_DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    with data_yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(yaml_payload, fh, sort_keys=False)

    for class_idx, class_key in enumerate(class_names):
        for variant, split in ((0, "train"), (1, "val")):
            img, boxes = _draw_starter_sample(class_key, variant=variant)
            stem = f"{class_key}_{split}_{variant + 1}"
            img_out = YOLO_DATASET_DIR / "images" / split / f"{stem}.jpg"
            lbl_out = YOLO_DATASET_DIR / "labels" / split / f"{stem}.txt"
            img.save(img_out, quality=92)
            lines = [
                f"{class_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                for cx, cy, w, h in boxes
            ]
            lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return data_yaml_path


def parse_yolo_dataset(dataset_dir: Path = YOLO_DATASET_DIR) -> dict[str, Any]:
    """Parse data.yaml, class names, and indexed image/label samples from a YOLOv8 dataset."""
    ensure_default_yolo_dataset()
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return {"names": [], "samples": [], "yaml_path": str(yaml_path)}

    with yaml_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    raw_names = cfg.get("names", [])
    if isinstance(raw_names, dict):
        max_idx = max(int(k) for k in raw_names) if raw_names else -1
        names = [raw_names.get(i, raw_names.get(str(i), f"class_{i}")) for i in range(max_idx + 1)]
    else:
        names = list(raw_names)

    samples: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            annotations: list[dict[str, Any]] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0]))
                        cx, cy, bw, bh = map(float, parts[1:5])
                        cls_name = names[cls_id] if 0 <= cls_id < len(names) else f"class_{cls_id}"
                        annotations.append(
                            {
                                "class_id": cls_id,
                                "class_name": cls_name,
                                "cx": cx,
                                "cy": cy,
                                "w": bw,
                                "h": bh,
                            }
                        )
            primary_class = annotations[0]["class_name"] if annotations else "unlabeled"
            samples.append(
                {
                    "split": split,
                    "filename": img_path.name,
                    "image_path": img_path,
                    "label_path": lbl_path if lbl_path.exists() else None,
                    "primary_class": primary_class,
                    "annotations": annotations,
                }
            )

    return {
        "yaml_path": str(yaml_path),
        "names": names,
        "samples": samples,
    }


def add_image_to_yolo_dataset(
    image_path: Path,
    class_name: str,
    bbox_norm: tuple[float, float, float, float] = (0.5, 0.5, 0.6, 0.6),
    split: str = "train",
) -> Path:
    """Add a collected image and YOLO bounding-box label to the YOLOv8 reference dataset."""
    dataset_info = parse_yolo_dataset()
    names: list[str] = dataset_info["names"]
    if class_name not in names:
        names.append(class_name)
        yaml_path = YOLO_DATASET_DIR / "data.yaml"
        with yaml_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        cfg["names"] = names
        cfg["nc"] = len(names)
        with yaml_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    class_id = names.index(class_name)
    img_dir = YOLO_DATASET_DIR / "images" / split
    lbl_dir = YOLO_DATASET_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{class_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
    dest_img = img_dir / f"{stem}.jpg"
    dest_lbl = lbl_dir / f"{stem}.txt"

    Image.open(image_path).convert("RGB").save(dest_img, quality=92)
    cx, cy, bw, bh = bbox_norm
    dest_lbl.write_text(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    return dest_img


def import_yolo_zip(zip_bytes: bytes) -> tuple[bool, str]:
    """Import a user-supplied YOLOv8 dataset zip (must contain data.yaml and images/labels)."""
    ensure_directories()
    temp_dir = DATA_DIR / f"_tmp_import_{uuid.uuid4().hex[:6]}"
    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            # Guard against zip slip
            for member in zf.infolist():
                resolved = (temp_dir / member.filename).resolve()
                if not str(resolved).startswith(str(temp_dir.resolve())):
                    return False, "Unsafe file path detected inside archive."
            zf.extractall(temp_dir)

        yaml_candidates = list(temp_dir.rglob("data.yaml"))
        if not yaml_candidates:
            return False, "No data.yaml found inside the uploaded YOLOv8 zip archive."

        src_root = yaml_candidates[0].parent
        if YOLO_DATASET_DIR.exists():
            shutil.rmtree(YOLO_DATASET_DIR)
        shutil.copytree(src_root, YOLO_DATASET_DIR)

        # Normalize data.yaml path field to local directory
        yaml_path = YOLO_DATASET_DIR / "data.yaml"
        with yaml_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        cfg["path"] = str(YOLO_DATASET_DIR)
        with yaml_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

        parsed = parse_yolo_dataset()
        return True, f"Imported YOLOv8 dataset with {len(parsed['names'])} classes and {len(parsed['samples'])} images."
    except zipfile.BadZipFile:
        return False, "Uploaded file is not a valid .zip archive."
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
