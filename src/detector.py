"""YOLOv8 disease detector and YOLOv8 dataset visual comparison engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.dataset_manager import parse_yolo_dataset
from src.knowledge_base import load_knowledge_base, resolve_disease_key

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass
class DetectionBox:
    """Single detected disease or canopy region."""

    label: str
    disease_key: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    area_pct: float = 0.0


@dataclass
class DatasetMatch:
    """Closest matching sample from the YOLOv8 reference dataset."""

    filename: str
    split: str
    class_name: str
    disease_key: str
    similarity_pct: float
    image_path: Path
    annotations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DetectionResult:
    """Full output of disease detection and dataset comparison."""

    mode_used: str
    primary_disease_key: str
    primary_display_name: str
    confidence_pct: float
    infected_area_pct: float
    severity: str
    boxes: list[DetectionBox]
    annotated_image: Image.Image
    dataset_matches: list[DatasetMatch]
    notes: list[str] = field(default_factory=list)


def _compute_image_signature(rgb_img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute HSV histogram, LAB color stats, and downsampled edge map for image comparison."""
    resized = cv2.resize(rgb_img, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist_hs, hist_hs, 0, 1, cv2.NORM_MINMAX)

    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_stats = np.concatenate([lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))])

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    edge_small = cv2.resize(edges, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
    norm = np.linalg.norm(edge_small)
    if norm > 0:
        edge_small /= norm
    return hist_hs, lab_stats, edge_small


def _similarity_score(
    sig_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    sig_b: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """Blend histogram correlation, LAB color distance, and edge similarity into 0..100 score."""
    hist_a, lab_a, edge_a = sig_a
    hist_b, lab_b, edge_b = sig_b

    hist_corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    hist_sim = max(0.0, min(1.0, (hist_corr + 1.0) / 2.0))

    lab_dist = float(np.linalg.norm(lab_a - lab_b))
    lab_sim = float(np.exp(-lab_dist / 95.0))

    edge_sim = float(np.dot(edge_a, edge_b))
    edge_sim = max(0.0, min(1.0, edge_sim))

    blended = 0.55 * hist_sim + 0.30 * lab_sim + 0.15 * edge_sim
    return round(blended * 100.0, 2)


def segment_lesion_regions(rgb_img: np.ndarray) -> tuple[float, list[tuple[int, int, int, int]]]:
    """Identify symptomatic leaf/canopy lesions via HSV masking and return infected % + bounding boxes."""
    h, w = rgb_img.shape[:2]
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)

    # Healthy green foliage mask
    healthy_green = cv2.inRange(hsv, np.array([34, 35, 35]), np.array([92, 255, 255]))

    # Symptomatic lesion hues: yellow chlorosis, orange rust, brown necrosis, dark blight, gray blast
    yellow_brown_rust = cv2.inRange(hsv, np.array([5, 35, 30]), np.array([33, 255, 255]))
    dark_necrotic = cv2.inRange(hsv, np.array([0, 15, 10]), np.array([35, 190, 95]))
    pale_gray_blast = cv2.inRange(hsv, np.array([0, 0, 130]), np.array([180, 48, 225]))

    lesion_mask = cv2.bitwise_or(yellow_brown_rust, dark_necrotic)
    lesion_mask = cv2.bitwise_or(lesion_mask, pale_gray_blast)
    # Exclude clearly vibrant green areas
    lesion_mask = cv2.bitwise_and(lesion_mask, cv2.bitwise_not(healthy_green))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel)

    plant_pixels = int(np.count_nonzero(healthy_green) + np.count_nonzero(lesion_mask))
    if plant_pixels < 100:
        plant_pixels = h * w
    infected_pct = round(min(100.0, (np.count_nonzero(lesion_mask) / max(1, plant_pixels)) * 100.0), 2)

    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(80, int(0.0025 * h * w))
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append((x, y, x + bw, y + bh))
        if len(boxes) >= 8:
            break

    return infected_pct, boxes


def classify_severity(disease_key: str, infected_pct: float) -> str:
    """Map infected canopy percentage to severity tier."""
    if disease_key == "healthy" or infected_pct < 3.0:
        return "Healthy / Minimal"
    if infected_pct < 15.0:
        return "Mild"
    if infected_pct < 35.0:
        return "Moderate"
    return "Severe"


def compare_with_yolo_dataset(
    query_image_path: Path,
    top_k: int = 4,
    crop_hint: str | None = None,
) -> list[DatasetMatch]:
    """Compare a collected image against all samples in the YOLOv8 reference dataset."""
    dataset = parse_yolo_dataset()
    kb = load_knowledge_base()
    query_rgb = np.array(Image.open(query_image_path).convert("RGB"))
    query_sig = _compute_image_signature(query_rgb)

    matches: list[DatasetMatch] = []
    normalized_hint = (crop_hint or "").strip().lower()

    for sample in dataset["samples"]:
        sample_path: Path = sample["image_path"]
        sample_rgb = np.array(Image.open(sample_path).convert("RGB"))
        sample_sig = _compute_image_signature(sample_rgb)
        sim = _similarity_score(query_sig, sample_sig)

        d_key = resolve_disease_key(sample["primary_class"], kb)
        # Slight tie-breaker bonus if user specified the crop type on collection
        if normalized_hint and normalized_hint not in ("auto / unknown", "general"):
            sample_crop = kb.get(d_key, {}).get("crop", "").lower()
            if normalized_hint.split()[0] in sample_crop:
                sim = min(99.5, round(sim + 4.5, 2))

        matches.append(
            DatasetMatch(
                filename=sample["filename"],
                split=sample["split"],
                class_name=sample["primary_class"],
                disease_key=d_key,
                similarity_pct=sim,
                image_path=sample_path,
                annotations=sample["annotations"],
            )
        )

    matches.sort(key=lambda m: m.similarity_pct, reverse=True)
    return matches[:top_k]


def draw_yolo_reference_boxes(image_path: Path, annotations: list[dict[str, Any]]) -> Image.Image:
    """Render ground-truth YOLO normalized boxes onto a reference dataset image."""
    rgb = np.array(Image.open(image_path).convert("RGB"))
    h, w = rgb.shape[:2]
    canvas = rgb.copy()
    for ann in annotations:
        cx, cy, bw, bh = ann["cx"], ann["cy"], ann["w"], ann["h"]
        x1 = max(0, int((cx - bw / 2) * w))
        y1 = max(0, int((cy - bh / 2) * h))
        x2 = min(w - 1, int((cx + bw / 2) * w))
        y2 = min(h - 1, int((cy + bh / 2) * h))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 197, 94), 2)
        label = ann.get("class_name", "object")
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (34, 197, 94),
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(canvas)


def _draw_detection_boxes(rgb_img: np.ndarray, boxes: list[DetectionBox]) -> Image.Image:
    """Draw predicted disease bounding boxes onto the query drone image."""
    canvas = rgb_img.copy()
    for box in boxes:
        x1, y1, x2, y2 = box.bbox_xyxy
        color = (34, 197, 94) if box.disease_key == "healthy" else (239, 68, 68)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        caption = f"{box.label} ({box.confidence * 100:.1f}%)"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(
            canvas,
            caption,
            (x1 + 4, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return Image.fromarray(canvas)


def list_available_weights() -> list[Path]:
    """List custom .pt YOLOv8 model weights inside the models/ directory."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(MODELS_DIR.glob("*.pt"))


def run_detection(
    image_path: Path,
    weights_path: Path | None = None,
    conf_threshold: float = 0.25,
    crop_hint: str | None = None,
) -> DetectionResult:
    """Run YOLOv8 inference (if crop weights available) + YOLOv8 dataset image comparison."""
    kb = load_knowledge_base()
    rgb_img = np.array(Image.open(image_path).convert("RGB"))
    h, w = rgb_img.shape[:2]
    infected_pct, lesion_boxes = segment_lesion_regions(rgb_img)
    matches = compare_with_yolo_dataset(image_path, top_k=4, crop_hint=crop_hint)

    notes: list[str] = []
    yolo_boxes: list[DetectionBox] = []
    mode_used = "YOLOv8 Dataset Visual Comparison + Lesion Analyzer"

    if weights_path is not None and weights_path.exists():
        try:
            from ultralytics import YOLO

            model = YOLO(str(weights_path))
            results = model.predict(source=str(image_path), conf=conf_threshold, verbose=False)
            if results:
                res = results[0]
                names = res.names or {}
                for b in res.boxes:
                    cls_id = int(b.cls[0].item())
                    raw_label = str(names.get(cls_id, f"class_{cls_id}"))
                    conf = float(b.conf[0].item())
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    d_key = resolve_disease_key(raw_label, kb)
                    box_area_pct = round(((x2 - x1) * (y2 - y1)) / max(1, h * w) * 100.0, 2)
                    yolo_boxes.append(
                        DetectionBox(
                            label=raw_label,
                            disease_key=d_key,
                            confidence=conf,
                            bbox_xyxy=(x1, y1, x2, y2),
                            area_pct=box_area_pct,
                        )
                    )
            if yolo_boxes:
                mode_used = f"YOLOv8 Model Inference ({weights_path.name}) + Dataset Comparison"
            else:
                notes.append(
                    f"YOLOv8 model '{weights_path.name}' returned 0 detections above {conf_threshold:.2f} confidence; "
                    "using YOLOv8 Dataset Comparison + Lesion Analyzer fallback."
                )
        except Exception as exc:
            notes.append(
                f"Could not run YOLOv8 weights '{weights_path.name}' ({exc}); "
                "using YOLOv8 Dataset Comparison + Lesion Analyzer fallback."
            )
    else:
        notes.append(
            "No custom crop-disease .pt weights selected. Using YOLOv8 reference dataset comparison "
            "and HSV lesion segmentation. Upload or place trained .pt weights in models/ anytime."
        )

    # Decide primary prediction
    if yolo_boxes:
        top_box = max(yolo_boxes, key=lambda b: b.confidence)
        primary_key = top_box.disease_key
        confidence_pct = round(top_box.confidence * 100.0, 2)
        final_boxes = yolo_boxes
        if primary_key != "healthy":
            box_coverage = sum(b.area_pct for b in yolo_boxes if b.disease_key != "healthy")
            infected_pct = round(max(infected_pct, min(100.0, box_coverage)), 2)
    else:
        if infected_pct < 3.0 and any(m.disease_key == "healthy" for m in matches):
            healthy_match = next(m for m in matches if m.disease_key == "healthy")
            primary_key = "healthy"
            confidence_pct = max(healthy_match.similarity_pct, 82.0)
            final_boxes = [
                DetectionBox(
                    label="Healthy Canopy",
                    disease_key="healthy",
                    confidence=confidence_pct / 100.0,
                    bbox_xyxy=(int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)),
                    area_pct=0.0,
                )
            ]
        elif matches:
            best_match = matches[0]
            # Prefer non-healthy match if significant lesion area was detected
            if infected_pct >= 5.0 and best_match.disease_key == "healthy" and len(matches) > 1:
                non_healthy = [m for m in matches if m.disease_key != "healthy"]
                if non_healthy:
                    best_match = non_healthy[0]
            primary_key = best_match.disease_key
            confidence_pct = best_match.similarity_pct
            display_lbl = kb.get(primary_key, {}).get("display_name", primary_key)
            final_boxes = [
                DetectionBox(
                    label=display_lbl,
                    disease_key=primary_key,
                    confidence=confidence_pct / 100.0,
                    bbox_xyxy=bbox,
                    area_pct=round(((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(1, h * w) * 100.0, 2),
                )
                for bbox in lesion_boxes
            ]
            if not final_boxes:
                final_boxes = [
                    DetectionBox(
                        label=display_lbl,
                        disease_key=primary_key,
                        confidence=confidence_pct / 100.0,
                        bbox_xyxy=(int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)),
                        area_pct=infected_pct,
                    )
                ]
        else:
            primary_key = "healthy"
            confidence_pct = 50.0
            final_boxes = []

    severity = classify_severity(primary_key, infected_pct)
    primary_display = kb.get(primary_key, {}).get("display_name", primary_key)
    annotated = _draw_detection_boxes(rgb_img, final_boxes)

    return DetectionResult(
        mode_used=mode_used,
        primary_disease_key=primary_key,
        primary_display_name=primary_display,
        confidence_pct=confidence_pct,
        infected_area_pct=infected_pct,
        severity=severity,
        boxes=final_boxes,
        annotated_image=annotated,
        dataset_matches=matches,
        notes=notes,
    )
