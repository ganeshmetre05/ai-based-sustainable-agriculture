"""Streamlit Application: AI-Based Sustainable Agriculture & Disease Detection Using Drone Imagery."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.dataset_manager import (
    add_image_to_yolo_dataset,
    delete_collected_image,
    ensure_default_yolo_dataset,
    get_collected_image_path,
    import_yolo_zip,
    load_collected_metadata,
    parse_yolo_dataset,
    save_collected_image,
    update_collected_detection,
    _draw_starter_sample,
)
from src.detector import (
    MODELS_DIR,
    draw_yolo_reference_boxes,
    list_available_weights,
    run_detection,
)
from src.knowledge_base import list_disease_options, load_knowledge_base
from src.recommender import (
    format_plan_json,
    format_plan_markdown,
    generate_treatment_plan,
)

st.set_page_config(
    page_title="AI Sustainable Agriculture | Drone Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom subtle styling
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #14532d 0%, #166534 55%, #15803d 100%);
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        color: #f0fdf4;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
        color: #dcfce7;
    }
    .treatment-card {
        background-color: rgba(22, 101, 52, 0.08);
        border-left: 4px solid #16a34a;
        padding: 1rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 0.85rem;
    }
    .warning-card {
        background-color: rgba(220, 38, 38, 0.08);
        border-left: 4px solid #dc2626;
        padding: 1rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Ensure starter YOLOv8 dataset and directories exist on launch
ensure_default_yolo_dataset()
MODELS_DIR.mkdir(parents=True, exist_ok=True)
kb = load_knowledge_base()

# Session state defaults
if "selected_image_id" not in st.session_state:
    st.session_state["selected_image_id"] = None
if "active_detection" not in st.session_state:
    st.session_state["active_detection"] = None

# Hero Header
st.markdown(
    """
    <div class="hero-banner">
        <h1>🌿 AI-Based Sustainable Agriculture &amp; Disease Detection Using Drone Imagery</h1>
        <p>Collect field &amp; drone imagery &rarr; Compare against YOLOv8 disease dataset &rarr; Detect crop disease &amp; severity &rarr; Recommend sustainable bio-pesticides &amp; precision spot-spraying</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: YOLOv8 Model Weights & System Status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ YOLOv8 Configuration")

    uploaded_pt = st.file_uploader(
        "Upload Trained YOLOv8 Weights (.pt)",
        type=["pt"],
        help="Upload your custom-trained YOLOv8 crop disease .pt model. It will be stored in models/.",
    )
    if uploaded_pt is not None:
        target_pt = MODELS_DIR / uploaded_pt.name
        target_pt.write_bytes(uploaded_pt.getvalue())
        st.success(f"Saved weights: {uploaded_pt.name}")

    available_weights = list_available_weights()
    weight_options = ["None (YOLOv8 Dataset Comparison Mode)"] + [p.name for p in available_weights]
    chosen_weight_name = st.selectbox("Active Detection Model", weight_options)
    selected_weights_path = (
        MODELS_DIR / chosen_weight_name
        if chosen_weight_name != weight_options[0]
        else None
    )

    conf_threshold = st.slider(
        "YOLOv8 Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    st.divider()
    collected_records = load_collected_metadata()
    yolo_info = parse_yolo_dataset()
    st.subheader("📊 Workspace Status")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Collected Images", len(collected_records))
    col_s2.metric("YOLOv8 Samples", len(yolo_info["samples"]))
    st.caption(f"YOLOv8 Dataset Classes: **{len(yolo_info['names'])}**")
    st.caption(f"Weights folder: `models/` ({len(available_weights)} `.pt` files)")

# ---------------------------------------------------------------------------
# Main Application Tabs
# ---------------------------------------------------------------------------
tab_collect, tab_detect, tab_pesticide, tab_dataset = st.tabs(
    [
        "1. 📷 Collect Drone Images",
        "2. 🔍 YOLOv8 Detection & Comparison",
        "3. 🧪 Sustainable Pesticide Recommender",
        "4. 🗂️ YOLOv8 Dataset Manager",
    ]
)

# ===========================================================================
# TAB 1: COLLECT DRONE IMAGES
# ===========================================================================
with tab_collect:
    st.subheader("Collect & Catalog Drone / Field Imagery")
    st.write(
        "Upload single or batch drone images (or capture directly from a connected camera), "
        "tag them with crop & plot metadata, and store them in the local collection for YOLOv8 comparison."
    )

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        input_mode = st.radio(
            "Image Acquisition Source",
            ["Upload Drone / Field Images", "Live Camera Capture", "Generate Sample Drone Capture (Demo)"],
            horizontal=True,
        )

        uploaded_files = []
        camera_capture = None
        demo_choice = None

        if input_mode == "Upload Drone / Field Images":
            uploaded_files = st.file_uploader(
                "Select one or more drone/field images",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
            )
        elif input_mode == "Live Camera Capture":
            camera_capture = st.camera_input("Capture leaf or canopy image")
        else:
            demo_options = list_disease_options(kb)
            demo_choice = st.selectbox(
                "Choose a simulated drone capture scenario",
                demo_options,
                format_func=lambda item: item[1],
            )

    with c_right:
        crop_type = st.selectbox(
            "Crop Type (Optional Hint)",
            ["Auto / Unknown", "Tomato", "Potato", "Rice", "Corn (Maize)", "Wheat", "Cotton"],
        )
        col_m1, col_m2 = st.columns(2)
        plot_id = col_m1.text_input("Field / Plot ID", value="Plot-A1")
        altitude_m = col_m2.number_input("Drone Altitude (m)", min_value=1.0, max_value=120.0, value=12.0, step=1.0)
        gps_coords = st.text_input("GPS Coordinates (optional)", placeholder="e.g., 12.9716, 77.5946")
        notes = st.text_input("Field Notes", placeholder="e.g., Morning flight, humid lower leaves")

        save_clicked = st.button("💾 Save to Collected Drone Gallery", type="primary", width="stretch")

    if save_clicked:
        saved_count = 0
        if input_mode == "Upload Drone / Field Images" and uploaded_files:
            for uf in uploaded_files:
                rec = save_collected_image(
                    image_bytes=uf.getvalue(),
                    original_name=uf.name,
                    crop=crop_type,
                    plot_id=plot_id,
                    altitude_m=altitude_m,
                    gps=gps_coords,
                    notes=notes,
                )
                st.session_state["selected_image_id"] = rec["id"]
                saved_count += 1
        elif input_mode == "Live Camera Capture" and camera_capture is not None:
            rec = save_collected_image(
                image_bytes=camera_capture.getvalue(),
                original_name="camera_capture.jpg",
                crop=crop_type,
                plot_id=plot_id,
                altitude_m=altitude_m,
                gps=gps_coords,
                notes=notes,
            )
            st.session_state["selected_image_id"] = rec["id"]
            saved_count = 1
        elif input_mode == "Generate Sample Drone Capture (Demo)" and demo_choice is not None:
            demo_key = demo_choice[0]
            demo_img, _ = _draw_starter_sample(demo_key, variant=2)
            buf = io.BytesIO()
            demo_img.save(buf, format="JPEG", quality=92)
            rec = save_collected_image(
                image_bytes=buf.getvalue(),
                original_name=f"drone_demo_{demo_key}.jpg",
                crop=kb[demo_key]["crop"] if demo_key != "healthy" else crop_type,
                plot_id=plot_id,
                altitude_m=altitude_m,
                gps=gps_coords,
                notes=notes or f"Demo capture ({demo_key})",
            )
            st.session_state["selected_image_id"] = rec["id"]
            saved_count = 1

        if saved_count > 0:
            st.success(f"Saved {saved_count} drone image(s)! Switch to Tab 2 to run YOLOv8 comparison & detection.")
            collected_records = load_collected_metadata()
        else:
            st.warning("Please upload or capture an image before saving.")

    st.divider()
    st.subheader("🖼️ Collected Drone Image Gallery")
    collected_records = load_collected_metadata()
    if not collected_records:
        st.info("No drone images collected yet. Upload an image above or generate a demo capture to begin.")
    else:
        filter_crop = st.selectbox(
            "Filter Gallery by Crop",
            ["All"] + sorted({rec.get("crop", "Auto / Unknown") for rec in collected_records}),
        )
        filtered = [
            rec for rec in collected_records
            if filter_crop == "All" or rec.get("crop") == filter_crop
        ]
        cols = st.columns(3)
        for idx, rec in enumerate(filtered):
            col = cols[idx % 3]
            img_path = get_collected_image_path(rec)
            with col:
                with st.container(border=True):
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    st.markdown(f"**{rec['original_name']}**")
                    st.caption(
                        f"Plot: `{rec['plot_id']}` | Crop: `{rec['crop']}` | Alt: `{rec['altitude_m']}m`"
                    )
                    last_det = rec.get("last_detection")
                    if last_det:
                        st.success(
                            f"Detected: {last_det['disease_name']} ({last_det['confidence_pct']}%, {last_det['severity']})"
                        )
                    else:
                        st.caption("Status: Not analyzed yet")

                    b1, b2 = st.columns(2)
                    if b1.button("Select for Scan", key=f"sel_{rec['id']}", width="stretch"):
                        st.session_state["selected_image_id"] = rec["id"]
                        st.toast(f"Selected {rec['original_name']} — open Tab 2 to run detection!")
                    if b2.button("Delete", key=f"del_{rec['id']}", width="stretch"):
                        delete_collected_image(rec["id"])
                        if st.session_state.get("selected_image_id") == rec["id"]:
                            st.session_state["selected_image_id"] = None
                        st.rerun()

# ===========================================================================
# TAB 2: YOLOV8 DETECTION & DATASET COMPARISON
# ===========================================================================
with tab_detect:
    st.subheader("YOLOv8 Disease Detection & Reference Dataset Comparison")
    collected_records = load_collected_metadata()

    if not collected_records:
        st.warning("Your collected gallery is empty. Collect or generate a drone image in Tab 1 first.")
    else:
        record_map = {rec["id"]: rec for rec in collected_records}
        rec_ids = list(record_map.keys())
        default_idx = 0
        if st.session_state["selected_image_id"] in record_map:
            default_idx = rec_ids.index(st.session_state["selected_image_id"])

        chosen_id = st.selectbox(
            "Choose a Collected Drone Image to Analyze",
            rec_ids,
            index=default_idx,
            format_func=lambda rid: (
                f"{record_map[rid]['original_name']} — Plot {record_map[rid]['plot_id']} "
                f"({record_map[rid]['crop']})"
            ),
        )
        st.session_state["selected_image_id"] = chosen_id
        active_rec = record_map[chosen_id]
        active_img_path = get_collected_image_path(active_rec)

        run_col1, run_col2 = st.columns([1.4, 2.6])
        with run_col1:
            st.image(str(active_img_path), caption=f"Input: {active_rec['original_name']}", width="stretch")
            run_btn = st.button("🚀 Compare with YOLOv8 Dataset & Detect Disease", type="primary", width="stretch")

        with run_col2:
            st.markdown("**Selected Image Metadata**")
            st.write(
                f"- **Plot ID:** `{active_rec['plot_id']}`\n"
                f"- **Crop Hint:** `{active_rec['crop']}`\n"
                f"- **Drone Altitude:** `{active_rec['altitude_m']} m`\n"
                f"- **Captured At:** `{active_rec['captured_at']}`\n"
                f"- **Detection Model:** `{chosen_weight_name}`"
            )
            st.info(
                "Clicking **Compare with YOLOv8 Dataset & Detect Disease** will run YOLOv8 inference (if `.pt` weights are active) "
                "and perform image-to-dataset comparison against all annotated samples in `data/yolo_dataset/`."
            )

        if run_btn:
            with st.spinner("Comparing drone imagery with YOLOv8 dataset and analyzing lesions..."):
                result = run_detection(
                    image_path=active_img_path,
                    weights_path=selected_weights_path,
                    conf_threshold=conf_threshold,
                    crop_hint=active_rec.get("crop"),
                )
            st.session_state["active_detection"] = {
                "image_id": chosen_id,
                "image_name": active_rec["original_name"],
                "plot_id": active_rec["plot_id"],
                "result": result,
            }
            update_collected_detection(
                chosen_id,
                {
                    "disease_key": result.primary_disease_key,
                    "disease_name": result.primary_display_name,
                    "confidence_pct": result.confidence_pct,
                    "infected_area_pct": result.infected_area_pct,
                    "severity": result.severity,
                },
            )

        active_det = st.session_state.get("active_detection")
        if active_det is not None and active_det.get("image_id") == chosen_id:
            res = active_det["result"]
            st.divider()
            st.caption(f"**Engine Mode:** {res.mode_used}")
            for note in res.notes:
                st.info(note)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Disease", res.primary_display_name)
            m2.metric("Confidence / Match", f"{res.confidence_pct:.1f}%")
            m3.metric("Infected Canopy Area", f"{res.infected_area_pct:.1f}%")
            m4.metric("Severity Level", res.severity)

            st.markdown("### 🔬 Side-by-Side YOLOv8 Image Comparison")
            cmp_left, cmp_right = st.columns(2)
            with cmp_left:
                st.image(
                    res.annotated_image,
                    caption=f"Collected Drone Image — Predicted: {res.primary_display_name}",
                    width="stretch",
                )
            with cmp_right:
                if res.dataset_matches:
                    top_match = res.dataset_matches[0]
                    ref_img = draw_yolo_reference_boxes(top_match.image_path, top_match.annotations)
                    st.image(
                        ref_img,
                        caption=(
                            f"Closest YOLOv8 Dataset Match: {top_match.class_name} "
                            f"({top_match.similarity_pct:.1f}% visual similarity, split: {top_match.split})"
                        ),
                        width="stretch",
                    )
                else:
                    st.warning("No YOLOv8 dataset samples available for comparison.")

            if res.dataset_matches:
                st.markdown("### 📚 Top YOLOv8 Dataset Reference Matches")
                match_cols = st.columns(len(res.dataset_matches))
                for m_col, match in zip(match_cols, res.dataset_matches):
                    with m_col:
                        with st.container(border=True):
                            ref_annotated = draw_yolo_reference_boxes(match.image_path, match.annotations)
                            st.image(ref_annotated, width="stretch")
                            st.markdown(f"**{kb.get(match.disease_key, {}).get('display_name', match.class_name)}**")
                            st.progress(min(1.0, max(0.0, match.similarity_pct / 100.0)))
                            st.caption(f"Similarity: **{match.similarity_pct:.1f}%** | `{match.split}`")

            if res.boxes:
                st.markdown("### 📦 Detected Bounding Regions")
                box_rows = [
                    {
                        "Label": b.label,
                        "KB Disease Key": b.disease_key,
                        "Confidence (%)": round(b.confidence * 100.0, 2),
                        "Region Area (%)": b.area_pct,
                        "BBox (x1, y1, x2, y2)": str(b.bbox_xyxy),
                    }
                    for b in res.boxes
                ]
                st.dataframe(pd.DataFrame(box_rows), width="stretch", hide_index=True)

            st.success(
                "Detection saved! Open **Tab 3 (Sustainable Pesticide Recommender)** to view tailored eco-friendly treatments and dosages."
            )

# ===========================================================================
# TAB 3: SUSTAINABLE PESTICIDE & IPM RECOMMENDER
# ===========================================================================
with tab_pesticide:
    st.subheader("Sustainable Pesticide, Bio-Control & Drone Spot-Spray Recommender")

    disease_options = list_disease_options(kb)
    disease_keys = [k for k, _ in disease_options]

    active_det = st.session_state.get("active_detection")
    default_disease_idx = 0
    default_sev_idx = 1  # Moderate
    if active_det is not None:
        det_res = active_det["result"]
        if det_res.primary_disease_key in disease_keys:
            default_disease_idx = disease_keys.index(det_res.primary_disease_key)
        sev_list = ["Healthy / Minimal", "Mild", "Moderate", "Severe"]
        if det_res.severity in sev_list:
            default_sev_idx = sev_list.index(det_res.severity)
        st.info(
            f"Loaded active detection from **{active_det['image_name']}** (Plot `{active_det['plot_id']}`): "
            f"**{det_res.primary_display_name}** — Severity: **{det_res.severity}** ({det_res.infected_area_pct:.1f}% area)."
        )

    p_col1, p_col2, p_col3, p_col4 = st.columns([1.6, 1.0, 1.0, 1.2])
    chosen_disease_key = p_col1.selectbox(
        "Target Disease / Condition",
        disease_keys,
        index=default_disease_idx,
        format_func=lambda k: f"{kb[k]['display_name']} ({kb[k]['crop']})",
    )
    chosen_severity = p_col2.selectbox(
        "Severity Level",
        ["Healthy / Minimal", "Mild", "Moderate", "Severe"],
        index=default_sev_idx,
    )
    field_acres = p_col3.number_input("Field Area (Acres)", min_value=0.1, max_value=5000.0, value=2.5, step=0.5)
    organic_only = p_col4.toggle("Organic & Bio-Pesticides Only", value=True)

    spot_fraction = st.slider(
        "Drone Spot-Spray Coverage Fraction (based on infected drone map)",
        min_value=0.10,
        max_value=1.00,
        value=0.35,
        step=0.05,
    )

    plan = generate_treatment_plan(
        disease_key=chosen_disease_key,
        severity=chosen_severity,
        field_area_acres=field_acres,
        organic_only=organic_only,
        spot_spray_fraction=spot_fraction,
    )

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Crop / Pathogen", f"{plan['crop']}")
    k2.metric("Spot-Spray Area", f"{plan['sprayed_acres_spot_mode']} / {plan['field_area_acres']} ac")
    k3.metric("Spray Carrier Volume", f"{plan['estimated_water_liters']} L")
    k4.metric("Pesticide Saved vs Blanket", f"{plan['pesticide_reduction_pct']}%")

    st.caption(f"**Pathogen:** {plan['pathogen_type']} | **Symptoms:** {plan['symptoms']}")

    st.markdown("### 🌱 Recommended Sustainable Bio-Pesticides & Organic Treatments")
    for idx, tx in enumerate(plan["eco_treatments"], start=1):
        stars = "★" * tx["eco_rating"] + "☆" * (5 - tx["eco_rating"])
        pollinator_badge = "🐝 Pollinator Safe" if tx.get("pollinator_safe") else "⚠️ Evening Spray Recommended"
        st.markdown(
            f"""
            <div class="treatment-card">
                <h4>Option {idx}: {tx['name']} &nbsp; | &nbsp; Eco-Rating: {stars} ({tx['eco_rating']}/5) &nbsp; | &nbsp; {pollinator_badge}</h4>
                <p>
                    <strong>Type:</strong> {tx['type']} &nbsp;&bull;&nbsp;
                    <strong>Active Ingredient:</strong> {tx['active_ingredient']}<br/>
                    <strong>Dosage per Liter:</strong> {tx['dosage_per_liter']} &nbsp;&bull;&nbsp;
                    <strong>Dosage per Acre:</strong> {tx['dosage_per_acre']}<br/>
                    <strong>Drone Application:</strong> {tx['application_method']} &nbsp;&bull;&nbsp;
                    <strong>Frequency:</strong> {tx['frequency']} &nbsp;&bull;&nbsp;
                    <strong>Pre-Harvest Interval (PHI):</strong> {tx['pre_harvest_interval_days']} day(s)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if plan.get("chemical_fallback"):
        fb = plan["chemical_fallback"]
        st.markdown(
            f"""
            <div class="warning-card">
                <h4>⚠️ Severe-Outbreak Targeted Chemical Fallback (Use Only as Last Resort)</h4>
                <p>
                    <strong>Product:</strong> {fb['name']} &nbsp;&bull;&nbsp;
                    <strong>Eco-Rating:</strong> {fb['eco_rating']}/5<br/>
                    <strong>Dosage:</strong> {fb['dosage_per_liter']} ({fb['dosage_per_acre']}) &nbsp;&bull;&nbsp;
                    <strong>PHI:</strong> {fb['pre_harvest_interval_days']} days<br/>
                    <strong>Safety Warning:</strong> {fb['warning']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif chosen_severity == "Severe" and organic_only and plan.get("chemical_fallback_available"):
        st.info(
            "Organic-only mode is enabled. Toggle off **Organic & Bio-Pesticides Only** above if you need to inspect "
            "the targeted low-dose chemical fallback for severe outbreaks."
        )

    ipm_col1, ipm_col2 = st.columns(2)
    with ipm_col1:
        st.markdown("### 🛡️ Integrated Pest Management (IPM) Practices")
        for tip in plan["ipm_practices"]:
            st.markdown(f"- {tip}")
    with ipm_col2:
        st.markdown("### 🌍 Sustainability & Ecosystem Impact")
        st.success(plan["sustainability_notes"])

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "⬇️ Download Field Advisory Report (.md)",
        data=format_plan_markdown(plan),
        file_name=f"treatment_plan_{plan['disease_key']}.md",
        mime="text/markdown",
        width="stretch",
    )
    dl2.download_button(
        "⬇️ Download Treatment Plan (.json)",
        data=format_plan_json(plan),
        file_name=f"treatment_plan_{plan['disease_key']}.json",
        mime="application/json",
        width="stretch",
    )

# ===========================================================================
# TAB 4: YOLOV8 DATASET MANAGER
# ===========================================================================
with tab_dataset:
    st.subheader("YOLOv8 Reference Dataset Manager")
    st.write(
        "Inspect the YOLOv8 dataset (`data/yolo_dataset/data.yaml`), import your own Roboflow/YOLOv8 `.zip` dataset, "
        "or promote collected drone images into labeled YOLOv8 training samples."
    )

    yolo_info = parse_yolo_dataset()

    ds_left, ds_right = st.columns(2)
    with ds_left:
        with st.container(border=True):
            st.markdown("#### 📥 Import Custom YOLOv8 Dataset (.zip)")
            st.caption("Archive must contain `data.yaml` and `images/` + `labels/` folders.")
            zip_file = st.file_uploader("Upload YOLOv8 dataset archive", type=["zip"])
            if zip_file is not None and st.button("Import YOLOv8 Zip", type="primary"):
                ok, msg = import_yolo_zip(zip_file.getvalue())
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with ds_right:
        with st.container(border=True):
            st.markdown("#### ➕ Add Collected Image to YOLOv8 Dataset")
            collected_records = load_collected_metadata()
            if not collected_records:
                st.caption("Collect at least one drone image in Tab 1 first.")
            else:
                add_rec_id = st.selectbox(
                    "Collected Image",
                    [r["id"] for r in collected_records],
                    format_func=lambda rid: next(r["original_name"] for r in collected_records if r["id"] == rid),
                    key="add_ds_rec",
                )
                add_class = st.selectbox("Assign Disease Class", list(kb.keys()), key="add_ds_cls")
                add_split = st.radio("Dataset Split", ["train", "val"], horizontal=True, key="add_ds_split")
                if st.button("Add Labeled Sample to YOLOv8 Dataset"):
                    rec_obj = next(r for r in collected_records if r["id"] == add_rec_id)
                    saved_lbl_img = add_image_to_yolo_dataset(
                        image_path=get_collected_image_path(rec_obj),
                        class_name=add_class,
                        split=add_split,
                    )
                    st.success(f"Added to YOLOv8 `{add_split}` split: `{saved_lbl_img.name}`")
                    st.rerun()

    st.divider()
    st.markdown(f"#### 📂 Active YOLOv8 Classes ({len(yolo_info['names'])})")
    st.code(", ".join(yolo_info["names"]) if yolo_info["names"] else "No classes found")

    if yolo_info["samples"]:
        class_filter = st.selectbox(
            "Filter Reference Samples by Class",
            ["All"] + yolo_info["names"],
        )
        shown_samples = [
            s for s in yolo_info["samples"]
            if class_filter == "All" or s["primary_class"] == class_filter
        ][:12]

        s_cols = st.columns(4)
        for idx, sample in enumerate(shown_samples):
            with s_cols[idx % 4]:
                with st.container(border=True):
                    annotated_ref = draw_yolo_reference_boxes(sample["image_path"], sample["annotations"])
                    st.image(annotated_ref, width="stretch")
                    st.caption(f"**{sample['primary_class']}** (`{sample['split']}`)")
                    st.caption(f"{sample['filename']} • {len(sample['annotations'])} box(es)")
