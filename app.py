"""Speech-based gender recognition app built with Streamlit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    ModelArtifactManager,
    PredictionHistoryManager,
)


st.set_page_config(page_title="Speech Gender Recognition", page_icon="🎤", layout="wide")


def inject_css() -> None:
    """Apply a polished custom theme for the Streamlit interface."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #071b2f 0%, #0f3d5e 100%);
            color: #f8fbff;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .main-title {
            font-size: 2.4rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: #dfeeff;
            font-size: 1.0rem;
        }
        .card {
            background: rgba(255,255,255,0.09);
            border: 1px solid rgba(255,255,255,0.14);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            box-shadow: 0 8px 24px rgba(0,0,0,0.16);
            backdrop-filter: blur(10px);
        }
        .stRadio > div {
            background: rgba(255,255,255,0.07);
            border-radius: 10px;
            padding: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_session_state() -> None:
    """Initialize session state values used across the app."""
    defaults = {
        "current_page": "Home",
        "latest_prediction": None,
        "latest_confidence": None,
        "latest_probabilities": None,
        "latest_features": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def get_model_manager() -> ModelArtifactManager:
    """Load the model manager once and reuse it across the app."""
    return ModelArtifactManager(base_dir=Path(__file__).resolve().parent)


@st.cache_resource(show_spinner=False)
def get_history_manager() -> PredictionHistoryManager:
    """Create the prediction history manager once for the app."""
    return PredictionHistoryManager(history_path=Path(__file__).resolve().parent / "prediction_history.csv")


def render_sidebar() -> None:
    """Render the sidebar navigation and app summary."""
    st.sidebar.image(
        "https://images.unsplash.com/photo-1516280440614-37939bbacd81?auto=format&fit=crop&w=200&q=80",
        use_container_width=True,
    )
    st.sidebar.title("🧠 Navigation")
    page = st.sidebar.radio(
        "Choose a page",
        ["🏠 Home", "🎤 Prediction", "📊 Visualization", "🕘 History", "ℹ️ Model Info"],
        index=0,
        key="current_page",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("This app uses a pre-trained model and scaler stored locally.")
    return page


def render_home_page() -> None:
    """Render the landing page with project overview and quick guidance."""
    st.markdown('<div class="main-title">Speech-Based Gender Recognition AI Agent</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">A polished Streamlit application that loads your pre-trained gender recognition model and predicts gender from acoustic voice features.</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.2, 0.8])
    with col1:
        st.markdown(
            """
            <div class="card">
                <h3>What this app does</h3>
                <p>Enter 20 acoustic features, scale them with the stored scaler, and predict whether the input corresponds to a female or male voice sample.</p>
                <ul>
                    <li>Modern Streamlit UI with a sidebar and responsive layout</li>
                    <li>Prediction, visualization, history, and model info pages</li>
                    <li>Graceful handling for missing model files and invalid inputs</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="card">
                <h3>Model artifacts</h3>
                <p>The app loads the following files directly:</p>
                <ul>
                    <li>gender_model.pkl</li>
                    <li>scaler.pkl</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction_page() -> None:
    """Render the prediction form and show the result."""
    st.markdown('<div class="main-title">Prediction Page</div>', unsafe_allow_html=True)
    st.caption("Enter all required acoustic features to generate a prediction.")

    manager = get_model_manager()
    if manager.error:
        st.error(manager.error)
        return

    history_manager = get_history_manager()

    with st.form("prediction_form"):
        st.markdown('<div class="card">', unsafe_allow_html=True)
        if manager.n_features < len(FEATURE_COLUMNS):
            st.info(
                f"The loaded model expects {manager.n_features} feature values, so the app maps the entered acoustic inputs to the compatible schema automatically."
            )
        cols = st.columns(2)
        feature_inputs: dict[str, float] = {}
        for index, feature in enumerate(FEATURE_COLUMNS):
            with cols[index % 2]:
                feature_inputs[feature] = st.number_input(
                    label=feature,
                    key=f"feature_{feature}",
                    value=0.0,
                    step=0.001,
                    format="%.6f",
                    help=FEATURE_DESCRIPTIONS.get(feature, "Acoustic feature value"),
                )
        st.markdown('</div>', unsafe_allow_html=True)

        submitted = st.form_submit_button("Predict Gender", use_container_width=True)

    if submitted:
        try:
            prediction, confidence, probabilities = manager.predict(feature_inputs)
            st.session_state.latest_prediction = prediction
            st.session_state.latest_confidence = confidence
            st.session_state.latest_probabilities = probabilities
            st.session_state.latest_features = feature_inputs

            record = {
                "timestamp": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                "prediction": prediction,
                "confidence": confidence if confidence is not None else "N/A",
                "feature_values": str(feature_inputs),
            }
            history_manager.append(record)

            st.success("Prediction completed successfully.")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Prediction Result")
            if confidence is not None:
                st.metric("Prediction", prediction, f"{confidence * 100:.2f}% confidence")
            else:
                st.metric("Prediction", prediction)
            st.markdown('</div>', unsafe_allow_html=True)

            if probabilities:
                prob_df = pd.DataFrame(
                    {"Label": list(probabilities.keys()), "Probability": list(probabilities.values())}
                ).sort_values("Probability", ascending=False)
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("Class Probabilities")
                st.bar_chart(prob_df.set_index("Label"))
                st.markdown('</div>', unsafe_allow_html=True)
        except ValueError as exc:
            st.error(f"Validation error: {exc}")
        except Exception as exc:  # pragma: no cover - defensive path
            st.error(f"Prediction failed: {exc}")


def render_visualization_page() -> None:
    """Render feature-importance and prediction visualization charts."""
    st.markdown('<div class="main-title">Visualization Page</div>', unsafe_allow_html=True)
    st.caption("Explore the model's behavior and inspect the input values used for the latest prediction.")

    manager = get_model_manager()
    if manager.error:
        st.error(manager.error)
        return

    importance = manager.feature_importance()
    if importance:
        importance_df = pd.DataFrame(importance, columns=["Feature", "Importance"])
        importance_df = importance_df.sort_values("Importance", ascending=False).head(10)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Top Feature Importance")
        fig = go.Figure(go.Bar(x=importance_df["Feature"], y=importance_df["Importance"], marker_color="#4fc3f7"))
        fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Feature importance is not available for this model.")

    if st.session_state.latest_probabilities:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Prediction Confidence")
        labels = list(st.session_state.latest_probabilities.keys())
        values = list(st.session_state.latest_probabilities.values())
        pie_fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.35))
        pie_fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(pie_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No prediction confidence is available yet. Run a prediction first.")

    if st.session_state.latest_features:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Entered Feature Values")
        feature_frame = pd.DataFrame(
            {"Feature": list(st.session_state.latest_features.keys()), "Value": list(st.session_state.latest_features.values())}
        )
        bar_fig = go.Figure(go.Bar(x=feature_frame["Feature"], y=feature_frame["Value"], marker_color="#8e6cff"))
        bar_fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(bar_fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No feature values available yet. Make a prediction to populate this chart.")


def render_history_page() -> None:
    """Render the stored prediction history and provide a CSV download."""
    st.markdown('<div class="main-title">Prediction History</div>', unsafe_allow_html=True)
    history_manager = get_history_manager()
    history = history_manager.load_history()

    if history.empty:
        st.info("No predictions recorded yet.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.dataframe(history, use_container_width=True)
    st.download_button(
        label="Download history as CSV",
        data=history_manager.export_csv_bytes(),
        file_name="prediction_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)


def render_model_info_page() -> None:
    """Render the model metadata and input/output descriptions."""
    st.markdown('<div class="main-title">Model Information</div>', unsafe_allow_html=True)
    manager = get_model_manager()
    if manager.error:
        st.error(manager.error)
        return

    info_cards = [
        ("Model Name", manager.model_name),
        ("Algorithm", manager.algorithm),
        ("Number of Features", str(manager.n_features)),
        ("Input Description", "20 acoustic voice features such as mean frequency, spectral entropy, and modulation index."),
        ("Output Description", "Binary gender classification: Female or Male."),
    ]

    for title, value in info_cards:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader(title)
        st.write(value)
        st.markdown('</div>', unsafe_allow_html=True)


def main() -> None:
    """Route the user to the correct page based on sidebar selection."""
    inject_css()
    initialize_session_state()
    page = render_sidebar()

    if page == "🏠 Home":
        render_home_page()
    elif page == "🎤 Prediction":
        render_prediction_page()
    elif page == "📊 Visualization":
        render_visualization_page()
    elif page == "🕘 History":
        render_history_page()
    else:
        render_model_info_page()


if __name__ == "__main__":
    main()
