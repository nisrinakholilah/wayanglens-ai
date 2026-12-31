import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="WayangLens AI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DYNAMIC PATHS
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SAMPLES_DIR = os.path.join(BASE_DIR, "data", "samples")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CLASS_NAMES_PATH = os.path.join(MODELS_DIR, "class_names.json")
LOGO_PATH = os.path.join(ASSETS_DIR, "logo.png")
IMG_SIZE = (224, 224)

# ==========================================
# EARTH TONE THEME + BOLD BATIK KAWUNG + FONTS
# ==========================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Force Light Mode Earth Tone + Prominent Batik Kawung Pattern */
    .stApp {
        background-color: #EFE5D5;
        background-image: url("data:image/svg+xml,%3Csvg width='100' height='100' viewBox='0 0 100 100' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='%235C3D28' fill-opacity='0.14' stroke='%23243B2E' stroke-width='1.4' stroke-opacity='0.22'%3E%3Cellipse cx='50' cy='25' rx='18' ry='23'/%3E%3Cellipse cx='50' cy='75' rx='18' ry='23'/%3E%3Cellipse cx='25' cy='50' rx='23' ry='18'/%3E%3Cellipse cx='75' cy='50' rx='23' ry='18'/%3E%3Ccircle cx='50' cy='50' r='7' fill='%23243B2E' fill-opacity='0.24' stroke='none'/%3E%3Ccircle cx='0' cy='0' r='5' fill='%235C3D28' fill-opacity='0.22' stroke='none'/%3E%3Ccircle cx='100' cy='0' r='5' fill='%235C3D28' fill-opacity='0.22' stroke='none'/%3E%3Ccircle cx='0' cy='100' r='5' fill='%235C3D28' fill-opacity='0.22' stroke='none'/%3E%3Ccircle cx='100' cy='100' r='5' fill='%235C3D28' fill-opacity='0.22' stroke='none'/%3E%3C/g%3E%3C/svg%3E");
        color: #1C1917;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1C1917;
    }

    h1, h2, h3 {
        font-family: 'Playfair Display', serif !important;
        color: #1B2D23 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #E4D7C3;
        border-right: 1px solid #C8B69E;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Sidebar Custom Nav Items */
    div[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left;
        justify-content: flex-start;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        font-weight: 500;
        font-size: 0.95rem;
        background-color: transparent;
        color: #1C1917;
        box-shadow: none;
        transition: all 0.2s ease;
    }

    div[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #D6C4AB;
        color: #1B2D23;
    }

    /* Active Nav Item (Dark Green Background) */
    div[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #243B2E !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }

    /* Hero Banner Bar on Homepage */
    .hero-banner {
        background: linear-gradient(135deg, #243B2E 0%, #3E2A1C 100%);
        color: #FFFFFF;
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        border-left: 6px solid #A67C52;
        box-shadow: 0 8px 24px rgba(28, 25, 23, 0.16);
        margin-bottom: 1.8rem;
    }

    .hero-banner h1 {
        color: #FFFFFF !important;
        font-family: 'Playfair Display', serif !important;
        font-size: 2rem;
        line-height: 1.3;
        margin: 0 0 0.6rem 0;
    }

    .hero-banner p {
        color: #ECE2CE;
        font-size: 1rem;
        margin: 0;
    }

    /* Main Page Title Bar */
    .section-bar {
        background: linear-gradient(135deg, #243B2E 0%, #3E2A1C 100%);
        color: #FFFFFF;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #A67C52;
        box-shadow: 0 4px 14px rgba(28, 25, 23, 0.14);
        margin-bottom: 1.2rem;
    }

    .section-bar h2 {
        color: #FFFFFF !important;
        font-family: 'Playfair Display', serif !important;
        margin: 0 !important;
        font-size: 1.7rem !important;
    }

    /* Subheading Bar */
    .sub-bar {
        display: inline-block;
        background-color: #FFFFFF;
        color: #1B2D23;
        padding: 0.45rem 1.1rem;
        border-radius: 8px;
        border-left: 4px solid #5C3D28;
        box-shadow: 0 2px 8px rgba(92, 61, 40, 0.10);
        margin: 0.8rem 0 0.7rem 0;
        font-family: 'Playfair Display', serif;
        font-weight: 700;
        font-size: 1.25rem;
    }

    /* Earth Tone Card */
    .earth-card {
        background-color: rgba(255, 255, 255, 0.95);
        border: 1px solid #C8B69E;
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        box-shadow: 0 4px 12px rgba(92, 61, 40, 0.08);
        margin-bottom: 1rem;
    }

    .pred-card {
        background-color: #243B2E;
        color: #FFFFFF;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        border-left: 6px solid #A67C52;
        margin-bottom: 1rem;
    }

    .pred-card h2 {
        color: #FFFFFF !important;
        margin: 0.25rem 0;
    }

    .pred-card p {
        color: #ECE2CE;
        margin: 0;
    }

    /* Tabs Container */
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        background-color: rgba(255, 255, 255, 0.92) !important;
        padding: 6px !important;
        border-radius: 12px !important;
        border: 1px solid #C8B69E !important;
        box-shadow: 0 3px 10px rgba(92, 61, 40, 0.08) !important;
        gap: 8px !important;
        width: fit-content !important;
        margin-bottom: 1rem !important;
    }

    /* Inactive Tab (White Pill) */
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        background-color: #FFFFFF !important;
        color: #1C1917 !important;
        border-radius: 9px !important;
        padding: 10px 26px !important;
        border: 1px solid #E4D7C3 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
        height: auto !important;
    }

    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background-color: #F5EFE6 !important;
        color: #1B2D23 !important;
    }

    /* Active Tab (Dark Green Pill) */
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #243B2E !important;
        color: #FFFFFF !important;
        border-color: #243B2E !important;
    }

    /* Remove red underline & bottom gray border */
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Metric Box (Current Score) */
    div[data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.95);
        border: 1px solid #C8B69E;
        border-left: 5px solid #243B2E;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        box-shadow: 0 3px 10px rgba(92, 61, 40, 0.08);
        width: fit-content;
        min-width: 180px;
    }

    /* Radio Group Box (Choose your answer) */
    div[data-testid="stRadio"] {
        background-color: rgba(255, 255, 255, 0.95);
        border: 1px solid #C8B69E;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 3px 10px rgba(92, 61, 40, 0.08);
        margin-bottom: 0.8rem;
    }

    /* Pill / Bar for Caption & Info Text */
    .info-pill {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.95);
        color: #1C1917;
        padding: 0.45rem 1rem;
        border-radius: 8px;
        border: 1px solid #C8B69E;
        border-left: 4px solid #A67C52;
        box-shadow: 0 2px 6px rgba(92, 61, 40, 0.08);
        font-size: 0.92rem;
        margin: 0.3rem 0 0.8rem 0;
    }

    /* Primary action buttons in main area */
    .stButton > button[kind="primary"] {
        background-color: #5C3D28;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #243B2E;
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CACHED LOADERS & HELPERS
# ==========================================
@st.cache_resource
def load_class_names():
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_resource
def load_model_cached(model_filename):
    path = os.path.join(MODELS_DIR, model_filename)
    return tf.keras.models.load_model(path)

@st.cache_data(show_spinner=False)
def load_thumbnail(img_path: str, max_size=(400, 400)):
    """Load & resize image safely with cache so gallery loads fast on Streamlit Cloud."""
    try:
        with Image.open(img_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail(max_size)
            return img.copy()
    except Exception:
        return None

def get_dataset_classes():
    if not os.path.exists(SAMPLES_DIR):
        return []
    return sorted([
        d for d in os.listdir(SAMPLES_DIR)
        if os.path.isdir(os.path.join(SAMPLES_DIR, d))
    ])

def get_images_in_class(class_folder):
    folder_path = os.path.join(SAMPLES_DIR, class_folder)
    if not os.path.exists(folder_path):
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp")
    return sorted([
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith(exts)
    ])

def get_all_sample_images():
    all_imgs = []
    for cls in get_dataset_classes():
        for p in get_images_in_class(cls):
            all_imgs.append((cls, p))
    return all_imgs

def run_prediction(image: Image.Image, model_filename: str, class_names: list):
    model = load_model_cached(model_filename)
    img_resized = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_batch, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    return preds, top_idx, class_names[top_idx], float(preds[top_idx]) * 100

def show_prediction_result(preds, top_label, top_conf, model_label, class_names, top_k=5):
    st.markdown(
        f"""
        <div class="pred-card">
            <span style="font-size:0.85rem; letter-spacing:1px; text-transform:uppercase; color:#D6C7B2;">
                Predicted Character ({model_label})
            </span>
            <h2>{top_label.replace('_', ' ').title()}</h2>
            <p>Confidence Score: <b>{top_conf:.2f}%</b></p>
        </div>
        """,
        unsafe_allow_html=True
    )

    top_k_idx = np.argsort(preds)[-top_k:][::-1]
    labels = [class_names[i].replace("_", " ").title() for i in top_k_idx][::-1]
    scores = [float(preds[i]) * 100 for i in top_k_idx][::-1]

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    bars = ax.barh(labels, scores, color="#5C3D28")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", color="#1C1917")
    ax.set_title(f"Top-{top_k} Class Probabilities", color="#1B2D23", fontweight="bold")
    ax.tick_params(colors="#1C1917")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for bar, s in zip(bars, scores):
        ax.text(min(s + 1.5, 93), bar.get_y() + bar.get_height() / 2, f"{s:.1f}%", va="center", fontsize=9, color="#1C1917")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==========================================
# SIDEBAR NAVIGATION (NO RADIO BUTTONS)
# ==========================================
NAV_ITEMS = [
    ("Home", "Home"),
    ("Testing", "Testing & Dataset"),
    ("Quiz", "Wayang Quiz"),
    ("Analytics", "Model Analytics"),
    ("About", "About"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Home"

with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=110)
    st.markdown("### WayangLens AI")
    st.caption("Digital Cultural Preservation")
    st.divider()

    for key, label in NAV_ITEMS:
        is_active = (st.session_state["active_page"] == key)
        if st.button(
            label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            width="stretch"
        ):
            st.session_state["active_page"] = key
            st.rerun()

    st.divider()
    st.caption("UAP Machine Learning")

page = st.session_state["active_page"]
class_names = load_class_names()

# ==========================================
# PAGE 1: HOME
# ==========================================
if page == "Home":
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=90)

    st.markdown(
        """
        <div class="hero-banner">
            <h1>WayangLens AI: Automated Identification of Indonesian Shadow Puppet Characters Using Transfer Learning (MobileNetV2 vs. ResNet50) for Digital Cultural Preservation</h1>
            <p>Explore 22 traditional Indonesian Wayang characters, test custom images with two deep learning models, and challenge yourself with an interactive quiz.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="sub-bar">Key Features</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            '<div class="earth-card"><b>Testing & Dataset Explorer</b><br>'
            'Browse shuffled sample images across all 22 characters or upload your own photo, choose MobileNetV2 or ResNet50, and run instant classification.</div>',
            unsafe_allow_html=True
        )
    with f2:
        st.markdown(
            '<div class="earth-card"><b>Wayang Quiz</b><br>'
            'Test your cultural knowledge by identifying random Wayang characters with instant feedback and live score tracking.</div>',
            unsafe_allow_html=True
        )
    with f3:
        st.markdown(
            '<div class="earth-card"><b>Model Analytics</b><br>'
            'Compare evaluation metrics (Accuracy, F1-Score Macro & Weighted) between MobileNetV2 and ResNet50 side by side.</div>',
            unsafe_allow_html=True
        )

# ==========================================
# PAGE 2: TESTING & DATASET EXPLORER
# ==========================================
elif page == "Testing":
    st.markdown('<div class="section-bar"><h2>Testing & Dataset Explorer</h2></div>', unsafe_allow_html=True)

    if "testing_mode" not in st.session_state:
        st.session_state["testing_mode"] = "dataset"

    t_col1, t_col2, _ = st.columns([1.2, 1.3, 2.5])
    with t_col1:
        if st.button(
            "Select from Dataset",
            key="tab_btn_ds",
            type="primary" if st.session_state["testing_mode"] == "dataset" else "secondary",
            width="stretch"
        ):
            st.session_state["testing_mode"] = "dataset"
            st.rerun()
    with t_col2:
        if st.button(
            "Upload Your Own Image",
            key="tab_btn_up",
            type="primary" if st.session_state["testing_mode"] == "upload" else "secondary",
            width="stretch"
        ):
            st.session_state["testing_mode"] = "upload"
            st.rerun()

    st.write("")

    # ---------------- TAB 1: SELECT FROM DATASET ----------------
    if st.session_state["testing_mode"] == "dataset":
        ds_classes = get_dataset_classes()
        if not ds_classes:
            st.warning("The `data/samples/` folder is empty or missing. Add subfolders per Wayang character containing sample images.")
        else:
            # Dedicated Classification View when a photo has been selected
            if "chosen_sample" in st.session_state and os.path.exists(st.session_state["chosen_sample"][1]):
                chosen_cls, chosen_path = st.session_state["chosen_sample"]
                if st.button("Back to Gallery"):
                    del st.session_state["chosen_sample"]
                    if "ds_result" in st.session_state:
                        del st.session_state["ds_result"]
                    st.rerun()

                st.markdown('<div class="sub-bar">Run Classification</div>', unsafe_allow_html=True)
                p_col1, p_col2 = st.columns([1, 1.3], gap="large")
                chosen_img = ImageOps.exif_transpose(Image.open(chosen_path)).convert("RGB")

                with p_col1:
                    st.image(chosen_img, caption=f"Selected: {chosen_cls.replace('_', ' ').title()}", width="stretch")

                with p_col2:
                    selected_model = st.selectbox(
                        "Choose Model Architecture:",
                        ["MobileNetV2", "ResNet50"],
                        key="model_select_ds"
                    )
                    model_file = (
                        "model_wayang_mobilenetv2.keras"
                        if selected_model == "MobileNetV2"
                        else "model_wayang_resnet50.keras"
                    )

                    if st.button("Test Model", key="btn_test_ds", type="primary"):
                        with st.spinner(f"Running inference with {selected_model}..."):
                            preds, _, label, conf = run_prediction(chosen_img, model_file, class_names)
                        st.session_state["ds_result"] = (preds, label, conf, selected_model)

                    if "ds_result" in st.session_state:
                        preds, label, conf, mod_name = st.session_state["ds_result"]
                        show_prediction_result(preds, label, conf, mod_name, class_names)

            # Gallery View (default)
            else:
                options = ["All Characters"] + ds_classes
                selected_filter = st.selectbox(
                    "Select Character Folder:",
                    options=options,
                    index=0,
                    format_func=lambda x: "All Characters (Show All Samples)" if x == "All Characters" else x.replace("_", " ").title()
                )

                if selected_filter == "All Characters":
                    if "shuffled_samples" not in st.session_state:
                        items = get_all_sample_images()
                        random.shuffle(items)
                        st.session_state["shuffled_samples"] = items
                    gallery_items = st.session_state["shuffled_samples"]
                    top_bar_l, top_bar_r = st.columns([3, 1])
                    with top_bar_l:
                        st.markdown(
                            f'<div class="info-pill">Showing <b>{len(gallery_items)} shuffled sample images</b> across all character folders.</div>',
                            unsafe_allow_html=True
                        )
                    with top_bar_r:
                        if st.button("Shuffle Again", width="stretch"):
                            items = get_all_sample_images()
                            random.shuffle(items)
                            st.session_state["shuffled_samples"] = items
                            st.rerun()
                else:
                    imgs = get_images_in_class(selected_filter)
                    gallery_items = [(selected_filter, p) for p in imgs]
                    st.markdown(
                        f'<div class="info-pill">Showing <b>{len(gallery_items)} sample images</b> in folder <code>{selected_filter}</code>.</div>',
                        unsafe_allow_html=True
                    )

                cols_per_row = 4
                for i in range(0, len(gallery_items), cols_per_row):
                    row_cols = st.columns(cols_per_row)
                    for col, (cls_name, img_path) in zip(row_cols, gallery_items[i:i + cols_per_row]):
                        with col:
                            thumb = load_thumbnail(img_path)
                            if thumb is not None:
                                st.image(thumb, caption=cls_name.replace("_", " ").title(), width="stretch")
                            else:
                                st.warning(f"Failed to load: {cls_name.replace('_', ' ').title()}")
                            if st.button("Select Photo", key=f"sel_{img_path}", width="stretch"):
                                st.session_state["chosen_sample"] = (cls_name, img_path)
                                if "ds_result" in st.session_state:
                                    del st.session_state["ds_result"]
                                st.rerun()

    # ---------------- TAB 2: UPLOAD YOUR OWN IMAGE ----------------
    else:
        uploaded = st.file_uploader("Upload a Wayang image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if uploaded:
            up_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            u_col1, u_col2 = st.columns([1, 1.3], gap="large")

            with u_col1:
                st.image(up_img, caption="Uploaded Image", width="stretch")

            with u_col2:
                selected_model_up = st.selectbox(
                    "Choose Model Architecture:",
                    ["MobileNetV2", "ResNet50"],
                    key="model_select_up"
                )
                model_file_up = (
                    "model_wayang_mobilenetv2.keras"
                    if selected_model_up == "MobileNetV2"
                    else "model_wayang_resnet50.keras"
                )

                if st.button("Test Model", key="btn_test_up", type="primary"):
                    with st.spinner(f"Running inference with {selected_model_up}..."):
                        preds, _, label, conf = run_prediction(up_img, model_file_up, class_names)
                    st.session_state["up_result"] = (preds, label, conf, selected_model_up)

                if "up_result" in st.session_state:
                    preds, label, conf, mod_name = st.session_state["up_result"]
                    show_prediction_result(preds, label, conf, mod_name, class_names)

# ==========================================
# PAGE 3: WAYANG QUIZ
# ==========================================
elif page == "Quiz":
    st.markdown('<div class="section-bar"><h2>Wayang Character Quiz</h2></div>', unsafe_allow_html=True)
    ds_classes = get_dataset_classes()

    if len(ds_classes) < 4:
        st.warning("Quiz mode requires at least 4 character folders inside `data/samples/`.")
    else:
        if "quiz_score" not in st.session_state:
            st.session_state.quiz_score = 0
            st.session_state.quiz_total = 0

        def generate_question():
            answer_class = random.choice(ds_classes)
            imgs = get_images_in_class(answer_class)
            while not imgs:
                answer_class = random.choice(ds_classes)
                imgs = get_images_in_class(answer_class)
            img_path = random.choice(imgs)
            wrong_options = random.sample([c for c in ds_classes if c != answer_class], 3)
            options = wrong_options + [answer_class]
            random.shuffle(options)
            st.session_state.quiz_q = {
                "img_path": img_path,
                "answer": answer_class,
                "options": options,
                "answered": False
            }

        if "quiz_q" not in st.session_state:
            generate_question()

        st.metric("Current Score", f"{st.session_state.quiz_score} / {st.session_state.quiz_total}")
        q = st.session_state.quiz_q

        q_col1, q_col2 = st.columns([1, 1.2], gap="large")
        with q_col1:
            q_thumb = load_thumbnail(q["img_path"], max_size=(600, 600))
            if q_thumb is not None:
                st.image(q_thumb, caption="Who is this Wayang character?", width="stretch")
        with q_col2:
            choice = st.radio(
                "Choose your answer:",
                q["options"],
                format_func=lambda x: x.replace("_", " ").title(),
                disabled=q["answered"]
            )
            if not q["answered"]:
                if st.button("Check Answer", type="primary"):
                    q["answered"] = True
                    st.session_state.quiz_total += 1
                    if choice == q["answer"]:
                        st.session_state.quiz_score += 1
                    st.rerun()
            else:
                if choice == q["answer"]:
                    st.success(f"Correct! That is **{q['answer'].replace('_', ' ').title()}**.")
                else:
                    st.error(f"Not quite! The correct answer is **{q['answer'].replace('_', ' ').title()}**.")
                if st.button("Next Question"):
                    generate_question()
                    st.rerun()

# ==========================================
# PAGE 4: MODEL ANALYTICS
# ==========================================
elif page == "Analytics":
    st.markdown('<div class="section-bar"><h2>Model Performance & Analytics</h2></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-pill">Comparison of <b>MobileNetV2</b> and <b>ResNet50</b> evaluated on the validation set (20% split).</div>',
        unsafe_allow_html=True
    )

    METRICS_DATA = {
        "Model": ["MobileNetV2", "ResNet50"],
        "Accuracy": [0.8844, 0.9346],
        "F1-Score (Macro)": [0.8820, 0.9360],
        "F1-Score (Weighted)": [0.8843, 0.9346],
    }

    metrics_df = pd.DataFrame(METRICS_DATA)
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    import io

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    x = np.arange(len(metrics_df["Model"]))
    width = 0.25

    ax.bar(x - width, metrics_df["Accuracy"], width, label="Accuracy", color="#243B2E")
    ax.bar(x, metrics_df["F1-Score (Macro)"], width, label="F1 (Macro)", color="#5C3D28")
    ax.bar(x + width, metrics_df["F1-Score (Weighted)"], width, label="F1 (Weighted)", color="#A67C52")

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], color="#1C1917", fontweight="bold")
    ax.set_ylabel("Score", color="#1C1917")
    ax.set_title("Model Evaluation Metrics Comparison", color="#1B2D23", fontweight="bold")
    ax.legend()
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    st.image(buf, width="stretch")

# ==========================================
# PAGE 5: ABOUT
# ==========================================
elif page == "About":
    st.markdown('<div class="section-bar"><h2>About WayangLens AI</h2></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="earth-card">
            <h3>Project Overview</h3>
            <p><b>WayangLens AI</b> is a Machine Learning Final Practical Exam (UAP) project dedicated to preserving Indonesia's traditional shadow puppetry heritage using deep learning.</p>
            <h3>About the Dataset</h3>
            <p>The dataset used in this research is obtained from photos of wayang (Indonesian shadow puppet show) on Google and several Instagram accounts of Indonesian wayang craftsmen. There are a total of 22 characters represented in the folder, with the number of photos (wayang) amounting to 6,576, which resulted from augmenting the initial set of 411 images with a .jpg extension.</p>
            <p>The names of the shadow puppet (wayang) characters used in this dataset are characters from the Mahabharata story, including Abimanyu, Anoman (Hanuman), Arjuna, Bagong, Baladewa, Bima (Bhima), Buta, Cakil, Durna (Drona), Dursasana, Duryudana, Gareng, Gatotkaca, Karna, Kresna (Krishna), Nakula Sadewa, Patih Sabrang, Petruk, Puntadewa, Semar, Sengkuni, and Togog.</p>
            <h3>Technical Details</h3>
            <ul>
                <li><b>Architectures:</b> MobileNetV2 & ResNet50 (Transfer Learning, ImageNet weights)</li>
                <li><b>Framework & Deployment:</b> TensorFlow/Keras & Streamlit Community Cloud</li>
                <li><b>Author:</b> Nisrina Kholilah Nazihah (202510370110135)</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True
    )