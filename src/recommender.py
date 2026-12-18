"""Sustainable pesticide, bio-control, and IPM recommendation engine."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from src.knowledge_base import load_knowledge_base


def generate_treatment_plan(
    disease_key: str,
    severity: str = "Moderate",
    field_area_acres: float = 1.0,
    organic_only: bool = True,
    spot_spray_fraction: float = 0.35,
) -> dict[str, Any]:
    """Generate a sustainable pesticide and drone spot-spraying recommendation plan."""
    kb = load_knowledge_base()
    info = kb.get(disease_key)
    if info is None:
        disease_key = next(iter(kb))
        info = kb[disease_key]

    is_healthy = disease_key == "healthy" or severity.startswith("Healthy")
    effective_fraction = 0.0 if is_healthy else max(0.1, min(1.0, spot_spray_fraction))
    if severity == "Mild":
        effective_fraction = min(effective_fraction, 0.25)
    elif severity == "Severe":
        effective_fraction = max(effective_fraction, 0.65)

    sprayed_acres = round(field_area_acres * effective_fraction, 2)
    water_volume_l = round(sprayed_acres * 160.0, 1)  # ~160 L/acre standard drone/foliar spray equiv.
    pesticide_saved_pct = 100.0 if is_healthy else round((1.0 - effective_fraction) * 100.0, 1)

    recommended_treatments = list(info.get("eco_treatments", []))
    fallback = info.get("targeted_chemical_fallback")

    include_fallback = (not organic_only) and (severity == "Severe") and (fallback is not None)

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "disease_key": disease_key,
        "disease_name": info["display_name"],
        "crop": info["crop"],
        "pathogen_type": info["pathogen_type"],
        "symptoms": info["symptoms"],
        "severity": severity,
        "field_area_acres": field_area_acres,
        "sprayed_acres_spot_mode": sprayed_acres,
        "estimated_water_liters": water_volume_l,
        "pesticide_reduction_pct": pesticide_saved_pct,
        "organic_only": organic_only,
        "eco_treatments": recommended_treatments,
        "chemical_fallback": fallback if include_fallback else None,
        "chemical_fallback_available": fallback,
        "ipm_practices": info.get("ipm_practices", []),
        "sustainability_notes": info.get("sustainability_notes", ""),
    }


def format_plan_markdown(plan: dict[str, Any]) -> str:
    """Format a treatment plan as a downloadable Markdown field advisory report."""
    lines = [
        "# AI-Based Sustainable Agriculture & Disease Detection Report",
        f"**Generated:** {plan['generated_at']}",
        "",
        "## 1. Diagnosis Summary",
        f"- **Crop:** {plan['crop']}",
        f"- **Detected Condition:** {plan['disease_name']}",
        f"- **Pathogen Type:** {plan['pathogen_type']}",
        f"- **Severity Level:** {plan['severity']}",
        f"- **Observed Symptoms:** {plan['symptoms']}",
        "",
        "## 2. Drone Precision Spot-Spraying Plan",
        f"- **Total Field Area:** {plan['field_area_acres']} acres",
        f"- **Targeted Spot-Spray Area:** {plan['sprayed_acres_spot_mode']} acres",
        f"- **Estimated Spray Carrier Volume:** {plan['estimated_water_liters']} L",
        f"- **Estimated Pesticide Reduction vs Blanket Spray:** {plan['pesticide_reduction_pct']}%",
        "",
        "## 3. Recommended Sustainable Pesticides & Bio-Controls",
    ]

    for idx, tx in enumerate(plan["eco_treatments"], start=1):
        lines.extend(
            [
                f"### Option {idx}: {tx['name']} (Eco-Rating: {tx['eco_rating']}/5)",
                f"- **Type:** {tx['type']}",
                f"- **Active Ingredient:** {tx['active_ingredient']}",
                f"- **Dosage per Liter:** {tx['dosage_per_liter']}",
                f"- **Dosage per Acre:** {tx['dosage_per_acre']}",
                f"- **Application Method:** {tx['application_method']}",
                f"- **Schedule:** {tx['frequency']}",
                f"- **Pre-Harvest Interval:** {tx['pre_harvest_interval_days']} days",
                f"- **Pollinator Safe:** {'Yes' if tx.get('pollinator_safe') else 'Use caution'}",
                "",
            ]
        )

    if plan.get("chemical_fallback"):
        fb = plan["chemical_fallback"]
        lines.extend(
            [
                "## 4. Severe-Outbreak Targeted Chemical Fallback (Last Resort)",
                f"- **Product:** {fb['name']}",
                f"- **Dosage:** {fb['dosage_per_liter']} ({fb['dosage_per_acre']})",
                f"- **Pre-Harvest Interval:** {fb['pre_harvest_interval_days']} days",
                f"- **Warning:** {fb['warning']}",
                "",
            ]
        )

    lines.append("## 5. Integrated Pest Management (IPM) & Sustainability Notes")
    for tip in plan["ipm_practices"]:
        lines.append(f"- {tip}")
    lines.append("")
    lines.append(f"**Sustainability Impact:** {plan['sustainability_notes']}")
    return "\n".join(lines)


def format_plan_json(plan: dict[str, Any]) -> str:
    """Serialize treatment plan to formatted JSON."""
    return json.dumps(plan, indent=2)
