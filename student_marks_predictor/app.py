"""Single-page Streamlit interface for the Student Marks Predictor."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train_model import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    generate_sample_data,
    train_and_save_model,
)


st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)

DEFAULT_INPUTS = {
    "study_hours": 4.0,
    "previous_marks": 65.0,
    "attendance_percentage": 85.0,
    "sleep_hours": 7.0,
    "practice_tests": 5,
}

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #ffffff;
    }
    .block-container {
        max-width: 900px;
        padding: 3rem 1.5rem 1.5rem;
    }
    h1, h2, h3 { color: #142D4E; }
    p, label, .stMarkdown { color: #34445A; }
    .app-heading { text-align: center; margin-bottom: 1.8rem; }
    .app-heading .eyebrow {
        color: #246BFD; font-size: .78rem; font-weight: 750;
        letter-spacing: .13em; text-transform: uppercase; margin-bottom: .5rem;
    }
    .app-heading h1 {
        color: #142D4E; font-size: clamp(2rem, 5vw, 2.8rem);
        margin: 0 0 .65rem;
    }
    .app-heading p {
        color: #53657A; font-size: 1.05rem;
        max-width: 680px; margin: 0 auto;
    }
    div[data-testid="stForm"] {
        border: 1px solid #E1E8F0; border-radius: 16px;
        padding: 1.5rem; background: #FFFFFF;
    }
    div[data-testid="stNumberInput"] label {
        color: #142D4E; font-weight: 650;
    }
    div[data-testid="stNumberInput"] input {
        border-color: #D7E0EA; border-radius: 8px;
    }
    div.stButton > button[kind="primaryFormSubmit"],
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {
        background: #246BFD; border-color: #246BFD; color: #FFFFFF;
        font-weight: 650; min-height: 2.8rem;
    }
    div[data-testid="stFormSubmitButton"] button {
        min-height: 2.8rem; border-radius: 8px;
    }
    .result-card {
        background: #F0F6FF; border: 1px solid #D5E5FA;
        border-radius: 16px; padding: 1.6rem; margin-top: 1.2rem;
        text-align: center;
    }
    .result-label {
        color: #53657A; font-size: .82rem; font-weight: 700;
        letter-spacing: .1em; text-transform: uppercase;
    }
    .result-number {
        color: #142D4E; font-size: clamp(2.8rem, 8vw, 4rem);
        line-height: 1.2; font-weight: 780; margin: .25rem 0;
    }
    .result-category { color: #246BFD; font-size: 1.1rem; font-weight: 700; }
    .estimate-note {
        color: #64748B; font-size: .88rem; text-align: center;
        margin-top: .9rem;
    }
    .app-footer {
        color: #64748B; font-size: .82rem; text-align: center;
        border-top: 1px solid #E8EDF3; margin-top: 2.3rem; padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle(model_mtime: float) -> dict[str, Any]:
    """Load the saved model, training it first if its artifact is missing."""
    del model_mtime
    if not DATA_PATH.exists():
        generate_sample_data(DATA_PATH)
    if not MODEL_PATH.exists():
        train_and_save_model(DATA_PATH, MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The saved model file has an invalid format. Retrain the model.")
    return bundle


def performance_category(marks: float) -> str:
    if marks >= 85:
        return "Excellent"
    if marks >= 70:
        return "Good"
    if marks >= 50:
        return "Average"
    return "Needs Improvement"


def reset_inputs() -> None:
    """Restore the input defaults and clear any previous prediction."""
    for key, value in DEFAULT_INPUTS.items():
        st.session_state[key] = value
    st.session_state.pop("prediction_result", None)


def main() -> None:
    st.markdown(
        """
        <div class="app-heading">
          <div class="eyebrow">A simple machine-learning demonstration</div>
          <h1>Student Marks Predictor</h1>
          <p>Enter a few student details to estimate examination marks out of 100.
          This tool is designed to make machine learning easy to try and understand.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0
        bundle = load_model_bundle(model_mtime)
    except (OSError, ValueError, EOFError, KeyError) as error:
        st.error(f"The prediction model could not be loaded: {error}")
        st.info("Run `python train_model.py` from this project folder, then reload the app.")
        return

    for key, value in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = value

    with st.form("prediction_form"):
        first_row = st.columns(2)
        with first_row[0]:
            study_hours = st.number_input(
                "Study Hours Per Day",
                min_value=0.0,
                max_value=16.0,
                step=0.5,
                key="study_hours",
                help="Average focused study time on a typical day. Example: 5 hours.",
            )
        with first_row[1]:
            previous_marks = st.number_input(
                "Previous Examination Marks",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key="previous_marks",
                help="Your previous exam result, out of 100. Example: 72 marks.",
            )

        second_row = st.columns(2)
        with second_row[0]:
            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key="attendance_percentage",
                help="Percentage of classes attended, from 0 to 100.",
            )
        with second_row[1]:
            sleep_hours = st.number_input(
                "Sleeping Hours Per Day",
                min_value=0.0,
                max_value=24.0,
                step=0.5,
                key="sleep_hours",
                help="Average sleep hours each day. Example: 7.5 hours.",
            )

        practice_tests = st.number_input(
            "Practice Tests Attempted",
            min_value=0,
            max_value=100,
            step=1,
            key="practice_tests",
            help="Number of practice tests completed. Example: 6 tests.",
        )

        actions = st.columns([3, 1])
        with actions[0]:
            predict_clicked = st.form_submit_button(
                "Predict Marks", type="primary", use_container_width=True
            )
        with actions[1]:
            st.form_submit_button(
                "Reset",
                on_click=reset_inputs,
                use_container_width=True,
            )

    if predict_clicked:
        values = {
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "attendance_percentage": attendance,
            "sleep_hours": sleep_hours,
            "practice_tests": practice_tests,
        }
        if not all(np.isfinite(value) for value in values.values()):
            st.error("Please enter a valid number for every field.")
        else:
            try:
                # Keep the existing feature order, estimator, and clipping logic.
                inputs = pd.DataFrame([values], columns=FEATURE_COLUMNS)
                predicted_marks = float(bundle["model"].predict(inputs)[0])
                predicted_marks = float(np.clip(predicted_marks, 0.0, 100.0))
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Prediction could not be completed: {error}")
            else:
                st.session_state["prediction_result"] = predicted_marks

    result = st.session_state.get("prediction_result")
    if result is not None:
        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-label">Predicted Examination Marks</div>
              <div class="result-number">{result:.1f}<span style="font-size:1.5rem">
              / 100</span></div>
              <div class="result-category">
              Performance Category: {performance_category(result)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(int(round(result)), text=f"{result:.1f} marks out of 100")
        st.markdown(
            "<div class='estimate-note'>This is an estimate based on synthetic "
            "sample data, not a guaranteed examination result.</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        "<div class='app-footer'>Developed using Python, Streamlit and "
        "Machine Learning.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
