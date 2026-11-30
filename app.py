import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Loan Delinquency Prediction",
    page_icon="🏦",
    layout="wide"
)


# ============================================================
# PATHS AND CONSTANTS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "models" / "loan_risk_model.joblib"

# Assumption: your dataset folder is named "data" and is beside app.py.
# Example:
# loan_delinquency_app/
#   app.py
#   data/
#     loan_delinquency_dataset.xlsx
#   models/
#     loan_risk_model.joblib
DATA_FOLDER_NAME = "data"
DATA_DIR = APP_DIR / DATA_FOLDER_NAME

# If your dataset has a different filename, the app automatically
# selects the only .xlsx/.xls/.csv file in DATA_DIR.
PREFERRED_DATASET_NAME = "loan_delinquency_dataset.xlsx"

DPD_MONTHS = [f"DPD_MONTH_{i}" for i in range(1, 12)]

FEATURE_NAMES = [
    "AGE",
    "MONTHLY_INCOME",
    "LOAN_AMOUNT",
    "OUTSTANDING_BALANCE",
    "DEBT_TO_INCOME_RATIO",
    "CREDIT_UTILIZATION",
    "CREDIT_SCORE",
    "ACTIVE_DELINQUENT_ACCOUNTS",
    "PREVIOUS_MISSED_PAYMENTS",
    "ON_TIME_PAYMENT_RATIO",
    "DPD_MONTH_1",
    "DPD_MONTH_2",
    "DPD_MONTH_3",
    "DPD_MONTH_4",
    "DPD_MONTH_5",
    "DPD_MONTH_6",
    "DPD_MONTH_7",
    "DPD_MONTH_8",
    "DPD_AVG_LAST_11M",
    "DPD_AVG_LAST_3M",
    "DPD_RECENT_TREND",
    "DPD_MAX_LAST_11M",
    "LOAN_TO_ANNUAL_INCOME_RATIO",
    "OUTSTANDING_BALANCE_RATIO",
    "EMPLOYMENT_CONTRACT",
    "EMPLOYMENT_OTHER",
    "EMPLOYMENT_SALARIED",
    "EMPLOYMENT_SELF-EMPLOYED"
]

DPD_OPTIONS = ["0–30", "31–60", "61–90", "91+"]

DPD_ENCODING = {
    "0-30": 0,
    "31-60": 1,
    "61-90": 2,
    "91+": 3
}

DPD_SEVERITY = {
    "0-30": 1,
    "31-60": 2,
    "61-90": 3,
    "91+": 4
}

EMPLOYMENT_TYPES = [
    "CONTRACT",
    "OTHER",
    "SALARIED",
    "SELF-EMPLOYED"
]

REQUIRED_COLUMNS = [
    "BORROWER_ID",
    "AGE",
    "EMPLOYMENT_TYPE",
    "MONTHLY_INCOME",
    "LOAN_AMOUNT",
    "OUTSTANDING_BALANCE",
    "DEBT_TO_INCOME_RATIO",
    "CREDIT_UTILIZATION",
    "CREDIT_SCORE",
    "ACTIVE_DELINQUENT_ACCOUNTS",
    "PREVIOUS_MISSED_PAYMENTS",
    "ON_TIME_PAYMENT_RATIO",
    *DPD_MONTHS
]


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model_bundle(model_path, model_mtime):
    model_file = Path(model_path)

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found:\n{model_file}")

    bundle = joblib.load(model_file)

    required_keys = ["model", "scaler", "feature_names"]
    for key in required_keys:
        if key not in bundle:
            raise ValueError(f"Model bundle is missing: {key}")

    return bundle


try:
    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0
    bundle = load_model_bundle(str(MODEL_PATH), model_mtime)

    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_names = list(bundle["feature_names"])
    threshold = float(bundle.get("threshold", 0.50))

except Exception as error:
    st.error("Unable to load the loan prediction model.")
    st.exception(error)
    st.stop()


if feature_names != FEATURE_NAMES:
    st.error("The model feature names or order do not match the application.")
    st.write("Features stored in model:", feature_names)
    st.write("Features expected by application:", FEATURE_NAMES)
    st.stop()


# ============================================================
# FIND AND LOAD PRELOADED DATASET
# ============================================================

def find_dataset_file():
    """
    Finds the dataset in the configured data folder.
    Preferred filename is used when present; otherwise, exactly
    one supported Excel/CSV file must be present.
    """
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found:\n{DATA_DIR}\n\n"
            f"Create this folder beside app.py and place the dataset inside it."
        )

    preferred_file = DATA_DIR / PREFERRED_DATASET_NAME
    if preferred_file.exists():
        return preferred_file

    supported_files = []
    for pattern in ("*.xlsx", "*.xls", "*.csv"):
        supported_files.extend(DATA_DIR.glob(pattern))

    if len(supported_files) == 1:
        return supported_files[0]

    if not supported_files:
        raise FileNotFoundError(
            f"No Excel or CSV dataset found in:\n{DATA_DIR}"
        )

    file_list = "\n".join(f"- {file.name}" for file in supported_files)
    raise ValueError(
        "More than one dataset file was found. Keep only the intended "
        "dataset in the data folder, or set PREFERRED_DATASET_NAME.\n\n"
        f"Files found:\n{file_list}"
    )


@st.cache_data(show_spinner="Loading the preloaded borrower dataset...")
def load_borrower_dataset(file_path, file_mtime):
    """
    Reads the local dataset once and caches it across Streamlit reruns.
    The file modification time is included so replacing the file refreshes
    the cached dataset automatically.
    """
    path = Path(file_path)

    if path.suffix.lower() == ".csv":
        dataframe = pd.read_csv(path)
    else:
        dataframe = pd.read_excel(path)

    # Remove accidental whitespace from column names.
    dataframe.columns = dataframe.columns.astype(str).str.strip()

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            "The preloaded dataset is missing required columns:\n"
            + ", ".join(missing_columns)
        )

    # Keep borrower IDs consistent for search and selection.
    dataframe["BORROWER_ID"] = (
        dataframe["BORROWER_ID"].astype("string").str.strip()
    )

    # Do not show rows without a borrower ID.
    dataframe = dataframe[
        dataframe["BORROWER_ID"].notna()
        & (dataframe["BORROWER_ID"] != "")
    ].copy()

    return dataframe


try:
    DATASET_PATH = find_dataset_file()
    dataset_mtime = DATASET_PATH.stat().st_mtime

    borrower_dataset = load_borrower_dataset(
        str(DATASET_PATH),
        dataset_mtime
    )

except Exception as error:
    st.error("Unable to load the preloaded borrower dataset.")
    st.write(
        "Expected dataset folder:",
        str(DATA_DIR)
    )
    st.exception(error)
    st.stop()


# ============================================================
# DPD NORMALIZATION
# ============================================================

def normalize_dpd(value):
    if pd.isna(value):
        raise ValueError("DPD value is missing.")

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)

        if numeric_value in [0, 1, 2, 3]:
            return int(numeric_value)

        raise ValueError(f"Unexpected numeric DPD value: {value}")

    value = str(value).strip()
    value = (
        value.replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
        .replace(" ", "")
        .upper()
    )

    if value in DPD_ENCODING:
        return DPD_ENCODING[value]

    raise ValueError(f"Unsupported DPD category: {value}")


def get_dpd_severity(value):
    return normalize_dpd(value) + 1


# ============================================================
# BUILD 28 MODEL FEATURES
# ============================================================

def build_borrower_features(data):
    """Convert one raw borrower record into the model's 28 features."""

    age = float(data["AGE"])
    monthly_income = float(data["MONTHLY_INCOME"])
    loan_amount = float(data["LOAN_AMOUNT"])
    outstanding_balance = float(data["OUTSTANDING_BALANCE"])
    debt_to_income_ratio = float(data["DEBT_TO_INCOME_RATIO"])
    credit_utilization = float(data["CREDIT_UTILIZATION"])
    credit_score = float(data["CREDIT_SCORE"])
    active_delinquent_accounts = float(data["ACTIVE_DELINQUENT_ACCOUNTS"])
    previous_missed_payments = float(data["PREVIOUS_MISSED_PAYMENTS"])
    on_time_payment_ratio = float(data["ON_TIME_PAYMENT_RATIO"])

    dpd_encoded = {}
    dpd_severity = {}

    for month in range(1, 12):
        column_name = f"DPD_MONTH_{month}"
        raw_value = data[column_name]
        dpd_encoded[column_name] = normalize_dpd(raw_value)
        dpd_severity[column_name] = get_dpd_severity(raw_value)

    severity_values = [
        dpd_severity[f"DPD_MONTH_{month}"]
        for month in range(1, 12)
    ]

    dpd_avg_last_11m = float(np.mean(severity_values))

    dpd_avg_last_3m = float(np.mean([
        dpd_severity["DPD_MONTH_9"],
        dpd_severity["DPD_MONTH_10"],
        dpd_severity["DPD_MONTH_11"]
    ]))

    recent_mean = np.mean([
        dpd_severity["DPD_MONTH_9"],
        dpd_severity["DPD_MONTH_10"],
        dpd_severity["DPD_MONTH_11"]
    ])

    previous_mean = np.mean([
        dpd_severity["DPD_MONTH_6"],
        dpd_severity["DPD_MONTH_7"],
        dpd_severity["DPD_MONTH_8"]
    ])

    dpd_recent_trend = float(recent_mean - previous_mean)
    dpd_max_last_11m = float(max(severity_values))

    if monthly_income <= 0:
        raise ValueError("Monthly income must be greater than zero.")

    if loan_amount <= 0:
        raise ValueError("Loan amount must be greater than zero.")

    loan_to_annual_income_ratio = loan_amount / (monthly_income * 12)
    outstanding_balance_ratio = outstanding_balance / loan_amount

    employment_type = str(data["EMPLOYMENT_TYPE"]).strip().upper()

    employment_values = {
        "EMPLOYMENT_CONTRACT": 0,
        "EMPLOYMENT_OTHER": 0,
        "EMPLOYMENT_SALARIED": 0,
        "EMPLOYMENT_SELF-EMPLOYED": 0
    }

    employment_column = f"EMPLOYMENT_{employment_type}"

    if employment_column not in employment_values:
        raise ValueError(f"Unsupported employment type: {employment_type}")

    employment_values[employment_column] = 1

    features = {
        "AGE": age,
        "MONTHLY_INCOME": monthly_income,
        "LOAN_AMOUNT": loan_amount,
        "OUTSTANDING_BALANCE": outstanding_balance,
        "DEBT_TO_INCOME_RATIO": debt_to_income_ratio,
        "CREDIT_UTILIZATION": credit_utilization,
        "CREDIT_SCORE": credit_score,
        "ACTIVE_DELINQUENT_ACCOUNTS": active_delinquent_accounts,
        "PREVIOUS_MISSED_PAYMENTS": previous_missed_payments,
        "ON_TIME_PAYMENT_RATIO": on_time_payment_ratio,
        "DPD_MONTH_1": dpd_encoded["DPD_MONTH_1"],
        "DPD_MONTH_2": dpd_encoded["DPD_MONTH_2"],
        "DPD_MONTH_3": dpd_encoded["DPD_MONTH_3"],
        "DPD_MONTH_4": dpd_encoded["DPD_MONTH_4"],
        "DPD_MONTH_5": dpd_encoded["DPD_MONTH_5"],
        "DPD_MONTH_6": dpd_encoded["DPD_MONTH_6"],
        "DPD_MONTH_7": dpd_encoded["DPD_MONTH_7"],
        "DPD_MONTH_8": dpd_encoded["DPD_MONTH_8"],
        "DPD_AVG_LAST_11M": dpd_avg_last_11m,
        "DPD_AVG_LAST_3M": dpd_avg_last_3m,
        "DPD_RECENT_TREND": dpd_recent_trend,
        "DPD_MAX_LAST_11M": dpd_max_last_11m,
        "LOAN_TO_ANNUAL_INCOME_RATIO": loan_to_annual_income_ratio,
        "OUTSTANDING_BALANCE_RATIO": outstanding_balance_ratio,
        "EMPLOYMENT_CONTRACT": employment_values["EMPLOYMENT_CONTRACT"],
        "EMPLOYMENT_OTHER": employment_values["EMPLOYMENT_OTHER"],
        "EMPLOYMENT_SALARIED": employment_values["EMPLOYMENT_SALARIED"],
        "EMPLOYMENT_SELF-EMPLOYED": employment_values["EMPLOYMENT_SELF-EMPLOYED"]
    }

    feature_df = pd.DataFrame([features], columns=feature_names)

    if feature_df.isnull().any().any():
        raise ValueError("Some model features are missing.")

    if not np.isfinite(feature_df.to_numpy(dtype=float)).all():
        raise ValueError("Some model features contain invalid numerical values.")

    return feature_df


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_borrower(raw_data):
    features = build_borrower_features(raw_data)

    scaled_features = scaler.transform(features)

    probability = float(
        model.predict_proba(scaled_features)[0][1]
    )

    prediction = 1 if probability >= threshold else 0

    return {
        "features": features,
        "probability": probability,
        "prediction": prediction
    }


# ============================================================
# APPLICATION HEADER AND NAVIGATION
# ============================================================

st.title("🏦 Loan Delinquency Prediction")
st.caption("Synthetic loan dataset | Logistic Regression + SMOTE")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Delinquency Prediction"]
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":
    st.header("Loan Portfolio Dashboard")

    # Synthetic V2 cohort statistics.
    total_loans = 9500
    worsened_loans = 2577
    not_worsened_loans = 6923
    worsening_rate = worsened_loans / total_loans * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Loans", f"{total_loans:,}")
    col2.metric("Worsened Loans", f"{worsened_loans:,}")
    col3.metric("Worsening Rate", f"{worsening_rate:.2f}%")

    st.divider()
    st.subheader("Loan Delinquency Distribution")

    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["Not Worsened", "Worsened"]
    values = [not_worsened_loans, worsened_loans]

    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.40}
    )
    ax.set_title("Loan Cohort")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info("Dashboard statistics are based on the synthetic V2 dataset.")


# ============================================================
# LOAN PREDICTION
# ============================================================

elif page == "Delinquency Prediction":
    st.header("Delinquency Prediction")

    prediction_mode = st.radio(
        "Select Borrower Type",
        ["New Borrower", "Existing Borrower"],
        horizontal=True
    )

    # ========================================================
    # EXISTING BORROWER - PRELOADED DATASET
    # ========================================================

    if prediction_mode == "Existing Borrower":
        st.subheader("Existing Borrower Prediction")

        st.success(
            f"Preloaded dataset available: {len(borrower_dataset):,} borrower records"
        )
        st.caption(f"Dataset: {DATASET_PATH.name}")

        # Search/filter borrower IDs instead of uploading the file.
        search_text = st.text_input(
            "Search Borrower ID",
            placeholder="Enter a borrower ID or part of an ID"
        )

        borrower_ids = (
            borrower_dataset["BORROWER_ID"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .sort_values()
            .tolist()
        )

        if search_text.strip():
            filtered_ids = [
                borrower_id for borrower_id in borrower_ids
                if search_text.strip().lower() in borrower_id.lower()
            ]
        else:
            filtered_ids = borrower_ids

        if not filtered_ids:
            st.warning("No borrower IDs match your search.")
        else:
            selected_borrower = st.selectbox(
                "Select Borrower ID",
                filtered_ids
            )

            matching_rows = borrower_dataset[
                borrower_dataset["BORROWER_ID"].astype(str)
                == selected_borrower
            ]

            if matching_rows.empty:
                st.warning("No record found for the selected borrower.")
            else:
                # If duplicate IDs exist, use the first matching row.
                borrower_row = matching_rows.iloc[0]
                borrower_data = borrower_row.to_dict()

                st.subheader("Borrower Details")
                col1, col2, col3 = st.columns(3)

                col1.write(f"**Borrower ID:** {borrower_data['BORROWER_ID']}")
                col1.write(f"**Age:** {borrower_data['AGE']}")

                col2.write(
                    f"**Monthly Income:** ₹{float(borrower_data['MONTHLY_INCOME']):,.0f}"
                )
                col2.write(
                    f"**Loan Amount:** ₹{float(borrower_data['LOAN_AMOUNT']):,.0f}"
                )

                col3.write(f"**Credit Score:** {borrower_data['CREDIT_SCORE']}")
                col3.write(f"**Employment:** {borrower_data['EMPLOYMENT_TYPE']}")

                with st.expander("View Complete DPD History"):
                    dpd_display = pd.DataFrame({
                        "Month": [f"Month {i}" for i in range(1, 12)],
                        "DPD Bucket": [
                            borrower_data[f"DPD_MONTH_{i}"]
                            for i in range(1, 12)
                        ]
                    })

                    st.dataframe(
                        dpd_display,
                        use_container_width=True,
                        hide_index=True
                    )

                if st.button(
                    "Predict Loan Delinquency",
                    type="primary",
                    use_container_width=True,
                    key="existing_borrower_predict"
                ):
                    try:
                        result = predict_borrower(borrower_data)
                        probability = result["probability"]
                        prediction = result["prediction"]

                        st.divider()
                        st.subheader("Prediction Result")
                        st.metric(
                            "Worsening Probability",
                            f"{probability * 100:.2f}%"
                        )
                        st.progress(min(max(probability, 0.0), 1.0))

                        if prediction == 1:
                            st.error("Predicted Class: Worsened")
                        else:
                            st.success("Predicted Class: Not Worsened")

                        st.caption(f"Classification threshold: {threshold:.2f}")

                        with st.expander("View the 28 Model Features"):
                            st.dataframe(
                                result["features"].T.rename(columns={0: "Value"}),
                                use_container_width=True
                            )

                    except Exception as error:
                        st.error("Prediction could not be completed.")
                        st.exception(error)


    # ========================================================
    # NEW BORROWER
    # ========================================================

    elif prediction_mode == "New Borrower":
        st.subheader("New Borrower Prediction")

        st.info(
            "Enter the borrower's financial, employment and DPD history information."
        )

        with st.form("new_borrower_form"):
            st.markdown("### Borrower Information")

            col1, col2, col3 = st.columns(3)

            with col1:
                age = st.number_input(
                    "Age", min_value=18, max_value=100, value=30
                )
                monthly_income = st.number_input(
                    "Monthly Income (₹)", min_value=1.0, value=50000.0
                )
                loan_amount = st.number_input(
                    "Loan Amount (₹)", min_value=1.0, value=200000.0
                )

            with col2:
                outstanding_balance = st.number_input(
                    "Outstanding Balance (₹)", min_value=0.0, value=150000.0
                )
                credit_score = st.number_input(
                    "Credit Score", min_value=0.0, max_value=1000.0, value=750.0
                )
                employment_type = st.selectbox(
                    "Employment Type", EMPLOYMENT_TYPES
                )

            with col3:
                debt_to_income_ratio = st.number_input(
                    "Debt-to-Income Ratio",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.30,
                    step=0.01
                )
                credit_utilization = st.number_input(
                    "Credit Utilization",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.40,
                    step=0.01
                )
                active_delinquent_accounts = st.number_input(
                    "Active Delinquent Accounts", min_value=0, value=0
                )

            previous_missed_payments = st.number_input(
                "Previous Missed Payments", min_value=0, value=1
            )
            on_time_payment_ratio = st.number_input(
                "On-Time Payment Ratio",
                min_value=0.0,
                max_value=1.0,
                value=0.90,
                step=0.01
            )

            st.markdown("### DPD History")
            st.caption("Select the DPD bucket for each month.")

            dpd_values = {}
            dpd_columns = st.columns(4)

            for month in range(1, 12):
                with dpd_columns[(month - 1) % 4]:
                    dpd_values[f"DPD_MONTH_{month}"] = st.selectbox(
                        f"DPD Month {month}",
                        DPD_OPTIONS,
                        index=0,
                        key=f"new_dpd_{month}"
                    )

            submitted = st.form_submit_button(
                "Predict Loan Delinquency",
                type="primary",
                use_container_width=True
            )

        if submitted:
            try:
                new_borrower_data = {
                    "AGE": age,
                    "MONTHLY_INCOME": monthly_income,
                    "LOAN_AMOUNT": loan_amount,
                    "OUTSTANDING_BALANCE": outstanding_balance,
                    "DEBT_TO_INCOME_RATIO": debt_to_income_ratio,
                    "CREDIT_UTILIZATION": credit_utilization,
                    "CREDIT_SCORE": credit_score,
                    "ACTIVE_DELINQUENT_ACCOUNTS": active_delinquent_accounts,
                    "PREVIOUS_MISSED_PAYMENTS": previous_missed_payments,
                    "ON_TIME_PAYMENT_RATIO": on_time_payment_ratio,
                    "EMPLOYMENT_TYPE": employment_type
                }

                new_borrower_data.update(dpd_values)

                result = predict_borrower(new_borrower_data)
                probability = result["probability"]
                prediction = result["prediction"]

                st.divider()
                st.subheader("Prediction Result")
                st.metric(
                    "Worsening Probability",
                    f"{probability * 100:.2f}%"
                )
                st.progress(min(max(probability, 0.0), 1.0))

                if prediction == 1:
                    st.error("Predicted Class: Worsened")
                else:
                    st.success("Predicted Class: Not Worsened")

                st.caption(f"Classification threshold: {threshold:.2f}")

                with st.expander("View the 28 Model Features"):
                    st.dataframe(
                        result["features"].T.rename(columns={0: "Value"}),
                        use_container_width=True
                    )

            except Exception as error:
                st.error("Prediction could not be completed.")
                st.exception(error)


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    "Educational project using synthetic data. Predictions are experimental "
    "and must not be used for real lending or financial decisions."
)
