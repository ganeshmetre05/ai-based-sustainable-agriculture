"""Knowledge base loader and disease/pesticide normalization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "pesticide_kb.json"

# Maps common YOLOv8 / PlantVillage / Roboflow class labels to canonical KB keys
CLASS_ALIASES: dict[str, str] = {
    "tomato_early_blight": "tomato_early_blight",
    "tomato___early_blight": "tomato_early_blight",
    "early_blight": "tomato_early_blight",
    "tomato_late_blight": "tomato_late_blight",
    "tomato___late_blight": "tomato_late_blight",
    "late_blight": "tomato_late_blight",
    "potato_late_blight": "potato_late_blight",
    "potato___late_blight": "potato_late_blight",
    "rice_leaf_blast": "rice_leaf_blast",
    "rice_blast": "rice_leaf_blast",
    "leaf_blast": "rice_leaf_blast",
    "corn_northern_leaf_blight": "corn_northern_leaf_blight",
    "corn_(maize)___northern_leaf_blight": "corn_northern_leaf_blight",
    "northern_leaf_blight": "corn_northern_leaf_blight",
    "corn_common_rust": "corn_common_rust",
    "corn_(maize)___common_rust_": "corn_common_rust",
    "common_rust": "corn_common_rust",
    "wheat_leaf_rust": "wheat_leaf_rust",
    "leaf_rust": "wheat_leaf_rust",
    "cotton_bacterial_blight": "cotton_bacterial_blight",
    "bacterial_blight": "cotton_bacterial_blight",
    "healthy": "healthy",
    "tomato___healthy": "healthy",
    "potato___healthy": "healthy",
    "corn_(maize)___healthy": "healthy",
    "rice_healthy": "healthy",
}


def load_knowledge_base(kb_path: Path = KB_PATH) -> dict[str, Any]:
    """Load the crop disease and sustainable pesticide JSON knowledge base."""
    with kb_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("diseases", {})


def resolve_disease_key(raw_label: str, kb: dict[str, Any] | None = None) -> str:
    """Resolve a raw YOLOv8 class label into a canonical knowledge-base disease key."""
    kb = kb if kb is not None else load_knowledge_base()
    normalized = (
        raw_label.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )
    if normalized in kb:
        return normalized
    if normalized in CLASS_ALIASES and CLASS_ALIASES[normalized] in kb:
        return CLASS_ALIASES[normalized]

    # Fuzzy substring fallback
    for key in kb:
        if key in normalized or normalized in key:
            return key
    for token in ("healthy", "late_blight", "early_blight", "blast", "rust", "bacterial"):
        if token in normalized:
            for key in kb:
                if token in key:
                    return key
    return "tomato_early_blight" if "tomato_early_blight" in kb else next(iter(kb))


def list_disease_options(kb: dict[str, Any] | None = None) -> list[tuple[str, str]]:
    """Return sorted (key, 'Display Name (Crop)') tuples for UI selectors."""
    kb = kb if kb is not None else load_knowledge_base()
    return [
        (key, f"{info['display_name']} — {info['crop']}")
        for key, info in kb.items()
    ]
