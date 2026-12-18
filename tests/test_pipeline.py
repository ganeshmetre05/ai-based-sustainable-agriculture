"""End-to-end smoke tests for dataset collection, YOLOv8 comparison, detection, and pesticide recommendation."""

from __future__ import annotations

import io
from pathlib import Path

from src.dataset_manager import (
    _draw_starter_sample,
    delete_collected_image,
    ensure_default_yolo_dataset,
    get_collected_image_path,
    parse_yolo_dataset,
    save_collected_image,
)
from src.detector import draw_yolo_reference_boxes, run_detection
from src.knowledge_base import load_knowledge_base, resolve_disease_key
from src.recommender import format_plan_markdown, generate_treatment_plan


def test_full_pipeline() -> None:
    kb = load_knowledge_base()
    assert len(kb) >= 8
    assert resolve_disease_key("Tomato___Early_blight", kb) == "tomato_early_blight"

    yaml_path = ensure_default_yolo_dataset()
    assert Path(yaml_path).exists()
    dataset = parse_yolo_dataset()
    assert len(dataset["names"]) == len(kb)
    assert len(dataset["samples"]) >= len(kb) * 2

    # Simulate collecting a drone image
    demo_img, _ = _draw_starter_sample("rice_leaf_blast", variant=3)
    buf = io.BytesIO()
    demo_img.save(buf, format="JPEG", quality=92)
    rec = save_collected_image(
        image_bytes=buf.getvalue(),
        original_name="test_rice_drone.jpg",
        crop="Rice",
        plot_id="Test-Plot-1",
        altitude_m=10.0,
    )

    try:
        img_path = get_collected_image_path(rec)
        result = run_detection(img_path, weights_path=None, crop_hint="Rice")
        assert result.primary_disease_key == "rice_leaf_blast", (
            f"Expected rice_leaf_blast, got {result.primary_disease_key}"
        )
        assert len(result.dataset_matches) > 0
        top_ref = draw_yolo_reference_boxes(
            result.dataset_matches[0].image_path,
            result.dataset_matches[0].annotations,
        )
        assert top_ref.size[0] > 0

        plan = generate_treatment_plan(
            disease_key=result.primary_disease_key,
            severity=result.severity,
            field_area_acres=3.0,
            organic_only=True,
        )
        assert plan["pesticide_reduction_pct"] > 0
        assert len(plan["eco_treatments"]) >= 1
        md = format_plan_markdown(plan)
        assert "Rice Leaf Blast" in md
    finally:
        delete_collected_image(rec["id"])


if __name__ == "__main__":
    test_full_pipeline()
    print("All pipeline smoke tests passed!")
