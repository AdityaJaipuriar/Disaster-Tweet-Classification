import os
import requests
import streamlit as st

st.set_page_config(
    page_title="Disaster Tweet Classifier",
    page_icon="🚨",
    layout="centered",
)

# Default to your live Modal FastAPI endpoint (can also be overridden via st.secrets or sidebar)
DEFAULT_API_URL = os.getenv(
    "API_URL",
    "https://adityajaipuriar30--disaster-tweet-classifier-fastapi-app.modal.run",
)
try:
    if "API_URL" in st.secrets:
        DEFAULT_API_URL = st.secrets["API_URL"]
except Exception:
    pass

CATEGORY_ICONS = {
    "flood": "🌊",
    "fire": "🔥",
    "earthquake": "🏚️",
    "storm": "🌪️",
    "transport": "🚧",
    "conflict_explosion": "💥",
    "casualties_general": "🚑",
    "none": "✅",
}

PRESET_EXAMPLES = {
    "Select a sample tweet...": ("", "", ""),
    "Real Emergency — Flash Flood": (
        "Help! There is a flood near my house. Water is rising fast. Please send help!",
        "flood",
        "Mumbai, India",
    ),
    "Real Emergency — Wildfire Evacuation": (
        "Mandatory evacuation ordered for North Canyon as wildfire jumps the highway.",
        "wildfire",
        "California",
    ),
    "Metaphorical — Commute Disaster": (
        "My Monday morning commute is an absolute disaster and my coffee spilled everywhere",
        "",
        "",
    ),
    "Metaphorical — Exam Trainwreck": (
        "That differential equations exam was a total trainwreck lol",
        "",
        "",
    ),
}

with st.sidebar:
    st.header("Backend Connection")
    api_base_url = st.text_input(
        "FastAPI Base URL",
        value=DEFAULT_API_URL.rstrip("/"),
        help="Your Modal FastAPI URL or http://127.0.0.1:8000 for local testing.",
    ).rstrip("/")

    if st.button("Ping / Warm Up Backend", use_container_width=True):
        with st.spinner("Waking up Modal container..."):
            try:
                health = requests.get(f"{api_base_url}/", timeout=30)
                if health.status_code == 200:
                    st.success("Backend is warm and ready!")
                else:
                    st.warning(f"Backend responded with status {health.status_code}")
            except requests.exceptions.RequestException as exc:
                st.error(f"Could not reach backend: {exc}")

    st.divider()
    st.caption("**Model:** Fine-tuned DistilBERT v2")
    st.caption("**Validation F1:** 0.8029 | **PR-AUC:** 0.8906")
    st.caption("**Decision Threshold:** 0.4708")

st.title("🚨 Disaster Tweet Classifier")
st.markdown(
    "Real-time emergency tweet detection powered by fine-tuned **DistilBERT** "
    "and domain-specific preprocessing."
)

selected_preset = st.selectbox("Try a quick example:", list(PRESET_EXAMPLES.keys()))
preset_text, preset_kw, preset_loc = PRESET_EXAMPLES[selected_preset]

with st.form("tweet_form"):
    tweet_text = st.text_area(
        "Tweet Text *",
        value=preset_text,
        height=110,
        placeholder="Paste or type a tweet to classify...",
    )
    col1, col2 = st.columns(2)
    with col1:
        keyword = st.text_input(
            "Keyword (optional)",
            value=preset_kw,
            placeholder="e.g., flood, earthquake, fire",
        )
    with col2:
        location = st.text_input(
            "Location (optional)",
            value=preset_loc,
            placeholder="e.g., Mumbai, India",
        )

    submitted = st.form_submit_button("Classify Tweet", type="primary", use_container_width=True)

if submitted:
    if not tweet_text.strip():
        st.warning("Please enter tweet text before classifying.")
    else:
        payload = {
            "text": tweet_text.strip(),
            "keyword": keyword.strip() or None,
            "location": location.strip() or None,
        }
        with st.spinner("Running DistilBERT inference (first cold start may take ~15s)..."):
            try:
                resp = requests.post(f"{api_base_url}/predict", json=payload, timeout=45)
                resp.raise_for_status()
                result = resp.json()

                is_disaster = result["label"] == "disaster"
                cat = result["category"]
                icon = CATEGORY_ICONS.get(cat, "📡")

                st.divider()
                if is_disaster:
                    st.error(f"### 🚨 REAL DISASTER DETECTED ({icon} {cat.replace('_', ' ').title()})")
                else:
                    st.success("### ✅ NOT A DISASTER (Metaphorical / Non-Emergency)")

                m1, m2, m3 = st.columns(3)
                m1.metric("Prediction Confidence", f"{result['confidence'] * 100:.2f}%")
                m2.metric("Disaster Probability", f"{result['disaster_probability'] * 100:.2f}%")
                m3.metric("Detected Language", result["language"].upper())

                st.progress(min(max(result["disaster_probability"], 0.0), 1.0))
                st.caption(
                    f"Decision threshold applied: **{result['threshold_used']}** "
                    f"(tuned for optimal validation F1-score)."
                )

                with st.expander("View Raw JSON Response"):
                    st.json(result)

            except requests.exceptions.Timeout:
                st.error(
                    "Request timed out while waiting for the Modal container to cold-start. "
                    "Click **Classify Tweet** again—the container should now be warm."
                )
            except requests.exceptions.RequestException as exc:
                st.error(f"API request failed: {exc}")