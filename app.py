import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
import base64
import random
from uuid import uuid4

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🌮",
    layout="wide"
)

# -----------------------------
# Configuration / defaults
# -----------------------------
DEFAULTS = {
    "loan_amount": 40000,
    "reason": "Cover an Unexpected Cost",
    "lender": "A",
    "employment_status": "Full Time",
    "employment_sector": "Unknown",
    "monthly_income": 5000,
    "housing_payment": 1500,
    "fico_score": 650,
    "bankruptcy": "No",
}

LENDER_PAYOUTS = {"A": 250, "B": 350, "C": 150}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# -----------------------------
# Load trained model
# -----------------------------
model_path = Path(__file__).parent / "my_model.pkl"
with open(model_path, "rb") as file:
    model = pickle.load(file)


# -----------------------------
# Helpers
# -----------------------------
def fico_category(score: int) -> str:
    if score < 580:
        return "Poor"
    if score < 670:
        return "Fair"
    if score < 740:
        return "Good"
    if score < 800:
        return "Very Good"
    return "Excellent"


def taco_rating(score: float) -> str:
    count = max(0, min(5, int(score * 5 + 0.5)))
    return " ".join(["🌮"] * count) if count else "0 / 5"


def clear_prediction():
    # Editing an input clears results from the previous applicant.
    st.session_state.last_result = None


def reset_applicant():
    # Button callbacks execute before Streamlit recreates the widgets.
    for key, value in DEFAULTS.items():
        st.session_state[key] = value
    clear_prediction()


def build_applicant_df(
    loan_amount, fico_score, monthly_income, housing_payment,
    bankruptcy, reason, employment_status, employment_sector, lender
):
    applicant = pd.DataFrame(0, index=[0], columns=model.feature_names_in_)

    applicant["Requested_Loan_Amount"] = loan_amount
    applicant["FICO_score"] = fico_score
    applicant["Monthly_Gross_Income"] = monthly_income
    applicant["Monthly_Housing_Payment"] = housing_payment
    applicant["Ever_Bankrupt_or_Foreclose"] = 1 if bankruptcy == "Yes" else 0

    reason_encoded = reason.lower().replace(" ", "_")
    if reason == "Debt Consolidation":
        # Preserve original dataset spelling / model feature name
        reason_encoded = "debt_conslidation"

    status_encoded = employment_status.lower().replace(" ", "_")
    sector_encoded = employment_sector.lower().replace(" ", "_")

    categorical_columns = [
        f"Reason_{reason_encoded}",
        f"Employment_Status_{status_encoded}",
        f"Employment_Sector_{sector_encoded}",
        f"Lender_{lender}"
    ]

    for column in categorical_columns:
        if column in applicant.columns:
            applicant[column] = 1

    return applicant


def score_all_lenders(
    loan_amount, fico_score, monthly_income, housing_payment,
    bankruptcy, reason, employment_status, employment_sector
):
    rows = []
    for lender in ["A", "B", "C"]:
        applicant = build_applicant_df(
            loan_amount, fico_score, monthly_income, housing_payment,
            bankruptcy, reason, employment_status, employment_sector, lender
        )
        approval_score = float(model.predict_proba(applicant)[0][1])
        prediction = int(model.predict(applicant)[0])
        payout_index = approval_score * LENDER_PAYOUTS[lender]
        rows.append({
            "Lender": lender,
            "Approval Score": approval_score,
            "Predicted Outcome": "Approved" if prediction == 1 else "Rejected",
            "Payout Index": payout_index,
        })
    lender_df = pd.DataFrame(rows)
    lender_df["Model Score"] = lender_df["Approval Score"].map(lambda x: f"{x:.2%}")
    lender_df["Score × Payout"] = lender_df["Payout Index"].map(lambda x: f"{x:,.2f}")
    return lender_df


def taco_celebration():
    """Full-screen taco + confetti celebration that restarts every approved click."""
    nonce = uuid4().hex
    rng = random.Random()
    tile_size = 900

    def svg_url(elements):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{tile_size}" '
            f'height="{tile_size}" viewBox="0 0 {tile_size} {tile_size}">'
            + "".join(elements) + "</svg>"
        )
        encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
        return f"data:image/svg+xml;base64,{encoded}"

    colors = ["#ff5252", "#ffd54f", "#64b5f6", "#69f0ae", "#e040fb", "#ffab40"]
    confetti = []
    for i in range(115):
        x, y = rng.randrange(tile_size), rng.randrange(tile_size)
        angle = rng.randrange(360)
        color = colors[i % len(colors)]
        confetti.append(
            f'<rect x="{x}" y="{y}" width="{rng.randint(6, 11)}" '
            f'height="{rng.randint(10, 18)}" rx="1" fill="{color}" '
            f'transform="rotate({angle} {x} {y})"/>'
        )

    # Use the actual taco emoji for a more recognizable taco look.
    # Most browsers render this much closer to the 🌮 emoji the user expects.
    tacos = []
    for row in range(4):
        for col in range(4):
            x = col * 220 + rng.randint(10, 80)
            y = row * 185 + rng.randint(5, 60)
            angle = rng.randint(-155, 155)
            size = rng.randint(84, 116)
            tacos.append(
                f'<text x="{x}" y="{y}" font-size="{size}" '
                f'font-family="Apple Color Emoji, Segoe UI Emoji, Noto Color Emoji, sans-serif" '
                f'transform="rotate({angle} {x} {y})">🌮</text>'
            )

    st.markdown(
        f"""
        <style>
        html body::before, html body::after {{
            content: "";
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            background-repeat: repeat;
            opacity: 0;
            animation-fill-mode: both;
            animation-iteration-count: 1;
            animation-timing-function: linear;
        }}
        html body::before {{
            z-index: 2147483646;
            background-size: {tile_size}px {tile_size}px;
            background-image: url("{svg_url(confetti)}");
            animation-name: confetti_{nonce};
            animation-duration: 12s;
        }}
        html body::after {{
            z-index: 2147483647;
            background-size: {tile_size}px {tile_size}px;
            background-image: url("{svg_url(tacos)}");
            animation-name: tacos_{nonce};
            animation-duration: 12s;
        }}
        @keyframes confetti_{nonce} {{
            0% {{ opacity: 0; background-position: 0px -900px; transform: scale(1.04); }}
            8% {{ opacity: 1; }}
            80% {{ opacity: 1; }}
            100% {{ opacity: 0; background-position: 160px 2400px; transform: scale(1); }}
        }}
        @keyframes tacos_{nonce} {{
            0% {{ opacity: 0; background-position: 0px -1000px; transform: scale(1.15); }}
            10% {{ opacity: 1; }}
            35% {{ opacity: 1; }}
            82% {{ opacity: 1; }}
            100% {{ opacity: 0; background-position: -140px 1800px; transform: scale(1); }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            html body::before, html body::after {{ display: none; }}
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Header
# -----------------------------
st.title("Loan Approval Prediction")
st.write("BUS 458 Final Project - Martin Lecole")
st.write(
    "Enter the applicant's information below to predict "
    "whether they are likely to be approved for a loan."
)
st.caption("Classroom demonstration only. Not intended for actual lending decisions.")
st.divider()
st.subheader("Applicant Financial Profile")

# -----------------------------
# Live applicant inputs (outside a form so FICO updates immediately)
# -----------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Loan & Lender")
    loan_amount = st.number_input(
        "Requested Loan Amount ($)",
        min_value=0,
        step=1000,
        key="loan_amount", on_change=clear_prediction
    )
    reason = st.selectbox(
        "Reason for Loan",
        [
            "Cover an Unexpected Cost",
            "Credit Card Refinancing",
            "Debt Consolidation",
            "Home Improvement",
            "Major Purchase",
            "Other"
        ],
        key="reason", on_change=clear_prediction
    )
    lender = st.selectbox("Selected Lender", ["A", "B", "C"], key="lender", on_change=clear_prediction)

with col2:
    st.subheader("Employment & Income")
    employment_status = st.selectbox(
        "Employment Status",
        ["Full Time", "Part Time", "Unemployed"],
        key="employment_status", on_change=clear_prediction
    )
    employment_sector = st.selectbox(
        "Employment Sector",
        [
            "Unknown",
            "Communication Services",
            "Consumer Discretionary",
            "Consumer Staples",
            "Energy",
            "Financials",
            "Health Care",
            "Industrials",
            "Information Technology",
            "Materials",
            "Real Estate",
            "Utilities"
        ],
        key="employment_sector", on_change=clear_prediction
    )
    monthly_income = st.slider(
        "Monthly Gross Income ($)", 0, 20000,
        key="monthly_income", on_change=clear_prediction, step=100
    )
    housing_payment = st.slider(
        "Monthly Housing Payment ($)", 0, 5000,
        key="housing_payment", on_change=clear_prediction, step=50
    )

with col3:
    st.subheader("Credit History")
    fico_score = st.slider("FICO Score", 300, 850, key="fico_score", on_change=clear_prediction, step=1)
    st.caption(f"FICO Category: **{fico_category(fico_score)}**")
    bankruptcy = st.selectbox(
        "Previous Bankruptcy or Foreclosure",
        ["No", "Yes"],
        key="bankruptcy", on_change=clear_prediction
    )

submit_col, reset_col = st.columns([1, 1])
with submit_col:
    predict_clicked = st.button("Predict Loan Approval", type="primary")
with reset_col:
    st.button("Reset Applicant Information", on_click=reset_applicant)

if predict_clicked:
    applicant = build_applicant_df(
        loan_amount, fico_score, monthly_income, housing_payment,
        bankruptcy, reason, employment_status, employment_sector, lender
    )
    prediction = int(model.predict(applicant)[0])
    approval_score = float(model.predict_proba(applicant)[0][1])
    lender_df = score_all_lenders(
        loan_amount, fico_score, monthly_income, housing_payment,
        bankruptcy, reason, employment_status, employment_sector
    )
    best_row = lender_df.sort_values("Payout Index", ascending=False, kind="stable").iloc[0]

    st.session_state.last_result = {
        "prediction": prediction,
        "approval_score": approval_score,
        "selected_lender": lender,
        "lender_df": lender_df,
        "best_lender": best_row["Lender"],
        "best_payout_index": float(best_row["Payout Index"]),
    }

# -----------------------------
# Results
# -----------------------------
if st.session_state.last_result is not None:
    result = st.session_state.last_result
    prediction = result["prediction"]
    approval_score = result["approval_score"]
    lender_df = result["lender_df"]
    selected_lender = result["selected_lender"]

    st.divider()
    st.subheader("Prediction Results")
    result_col, score_col = st.columns([2, 1])

    with result_col:
        if prediction == 1:
            st.success("Predicted Outcome: Approved")
            st.markdown("### 🌮 It's Taco Time! 🎉")
            if predict_clicked:
                taco_celebration()
        else:
            st.error("Predicted Outcome: Rejected")
            st.markdown("### 🌮 No Taco Time")
            st.write("This applicant was predicted not to be approved by the selected lender.")

    with score_col:
        st.metric("Model Approval Score", f"{approval_score:.2%}")
        st.progress(approval_score)
        st.caption(f"Selected lender: {selected_lender}")
        st.markdown(f"**Taco Score:** {taco_rating(approval_score)}")

    st.caption(
        "The approval score is a class-balanced model output, not a calibrated "
        "probability or a guarantee of loan approval."
    )

    st.subheader("Lender Comparison")
    display_df = lender_df[["Lender", "Model Score", "Predicted Outcome", "Score × Payout"]].copy()
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    best_col, info_col = st.columns([1, 2])
    with best_col:
        st.metric("Highest Payout Index Lender", result["best_lender"])
        st.metric("Highest Payout Index", f"{result['best_payout_index']:,.2f}")
    with info_col:
        st.info(
            f"Lender **{result['best_lender']}** has the highest illustrative score × payout index "
            f"(A=${LENDER_PAYOUTS['A']}, B=${LENDER_PAYOUTS['B']}, C=${LENDER_PAYOUTS['C']} per approval). "
            "These class-balanced scores are not calibrated probabilities, so this index is not "
            "expected revenue. The notebook uses a separate unweighted tree for expected-payout routing."
        )

st.divider()
st.caption("BUS 458 - Loan Data Analysis | NC State University")
