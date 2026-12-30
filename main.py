
import pandas as pd
from pathlib import Path

# Load the outbreak dataset
DATA_DIR = Path("data")

outbreak = pd.read_csv(DATA_DIR / "encoded_outbreak.csv")

# Remove automatically generated index column
if "Unnamed: 0" in outbreak.columns:
    outbreak = outbreak.drop(columns=["Unnamed: 0"])

# Extract month and year from ward_mnth_yr
date_parts = outbreak["ward_mnth_yr"].str.extract(
    r"_(\d{2})_(\d{4})$"
)

outbreak["month"] = date_parts[0].astype(int)
outbreak["year"] = date_parts[1].astype(int)

# Create a proper date column
outbreak["date"] = pd.to_datetime(
    outbreak["year"].astype(str) + "-" +
    outbreak["month"].astype(str).str.zfill(2) + "-01"
)

# Display the prepared dataset
print("PREPARED OUTBREAK DATASET")
print(outbreak.head())

print("\nDATASET INFORMATION")
print(outbreak.info())

print("\nMISSING VALUES")
print(outbreak.isnull().sum())

print("\nTARGET VARIABLE")
print(outbreak["suspected_cases"].describe())


# STEP 2: INVESTIGATE MISSING VALUES AND METADATA

print("\n========== MISSING VALUE INVESTIGATION ==========")

missing_records = outbreak[
    outbreak["dog_pop"].isnull() |
    outbreak["vax_coverage"].isnull()
]

print("\nRecords with missing dog population or vaccination coverage:")
print(missing_records[
    ["ward_mnth_yr", "Ward", "dog_pop", "vax_coverage", "suspected_cases"]
].to_string(index=False))

print("\nTotal incomplete records:", len(missing_records))

print("\n========== NUMERICAL VARIABLE SUMMARY ==========")

print(outbreak.describe().round(2))

print("\n========== DATASET METADATA ==========")

metadata = pd.read_excel(DATA_DIR / "metadata.xlsx")

print(metadata.to_string(index=False))


# STEP 3: INVESTIGATE RELATIONSHIPS BETWEEN VARIABLES

print("\n========== TARGET VARIABLE RELATIONSHIPS ==========")

# Select numerical columns
numeric_data = outbreak.select_dtypes(include="number")

# Calculate correlations
correlations = numeric_data.corr()

print("\nCorrelation with suspected cases:")
print(
    correlations["suspected_cases"]
    .sort_values(ascending=False)
    .round(3)
)

# Check possible relationships between case-related variables
print("\n========== CASE VARIABLE COMPARISON ==========")

case_columns = [
    "suspected_cases",
    "n_Known",
    "n_Unknown",
    "n_Domestic dog",
    "n_livestock",
    "n_wildlife",
    "n_Killed"
]

print(outbreak[case_columns].describe().round(2))

# Check whether n_Known and n_Unknown add up to suspected_cases
outbreak["known_unknown_total"] = (
    outbreak["n_Known"] + outbreak["n_Unknown"]
)

print("\nRecords where n_Known + n_Unknown equals suspected_cases:")
print(
    (outbreak["known_unknown_total"] == outbreak["suspected_cases"])
    .value_counts()
)

print("\n========== CHECK COMPLETED ==========")


# STEP 4: CHECK FEATURE RELATIONSHIPS AND TIME GAPS

print("\n========== CHECKING n_Killed ==========")

print(
    "Records where n_Killed equals suspected_cases:",
    (outbreak["n_Killed"] == outbreak["suspected_cases"]).sum()
)

print("\nSample comparison:")
print(
    outbreak[
        ["Ward", "date", "suspected_cases", "n_Killed",
         "n_Not vaccinated", "n_Known", "n_Unknown"]
    ].head(15).to_string(index=False)
)

print("\n========== CHECKING CONSECUTIVE MONTHS ==========")

# Sort records by ward and date
outbreak_sorted = outbreak.sort_values(["Ward", "date"]).copy()

# Calculate the number of months between consecutive observations
outbreak_sorted["months_gap"] = (
    outbreak_sorted.groupby("Ward")["date"]
    .diff()
    .dt.days / 30.4375
)

# Identify records with approximately one-month gaps
consecutive = outbreak_sorted[
    outbreak_sorted["months_gap"].between(0.8, 1.2)
]

print("Total ward-month records:", len(outbreak_sorted))
print("Records following approximately one month:", len(consecutive))
print(
    "Percentage with consecutive monthly observations:",
    round(len(consecutive) / len(outbreak_sorted) * 100, 2), "%"
)

print("\n========== INVESTIGATION COMPLETE ==========")


# STEP 5: PREPARE DATA FOR MACHINE LEARNING

print("\n========== PREPARING MODEL DATA ==========")

# Arrange records by ward and date
lagged = outbreak.sort_values(["Ward", "date"]).copy()

# Identify each month
lagged["period"] = lagged["date"].dt.to_period("M")

# Create previous-month information
features = [
    "suspected_cases",
    "n_Domestic dog",
    "n_livestock",
    "n_wildlife",
    "n_Not vaccinated",
    "n_Vaccinated",
    "dog_pop",
    "vax_coverage"
]

for column in features:
    lagged[f"previous_{column}"] = (
        lagged.groupby("Ward")[column].shift(1)
    )

# Identify the previous month for each ward
lagged["previous_period"] = (
    lagged.groupby("Ward")["period"].shift(1)
)

# Keep records where the previous observation is exactly
# one calendar month earlier
lagged["month_difference"] = (
    lagged["period"].astype("int64")
    - lagged["previous_period"].astype("int64")
)

model_data = lagged[
    lagged["month_difference"] == 1
].copy()

# Remove records with missing previous-month information
model_data = model_data.dropna(
    subset=[f"previous_{column}" for column in features]
)

print("Original records:", len(outbreak))
print("Usable model records:", len(model_data))

print("\nModel dataset preview:")
print(
    model_data[
        [
            "Ward",
            "previous_period",
            "period",
            "previous_suspected_cases",
            "suspected_cases"
        ]
    ].head(10).to_string(index=False)
)

# Save the prepared dataset
from pathlib import Path

Path("outputs").mkdir(exist_ok=True)

model_data.to_csv(
    "outputs/rabies_model_dataset.csv",
    index=False
)

print("\nDataset saved successfully!")


# =====================================================
# STEP 6: TRAIN AND COMPARE MACHINE LEARNING MODELS
# =====================================================

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("\n========== STEP 6: MACHINE LEARNING ==========")

# 1. Select input variables
numeric_features = [
    "previous_suspected_cases",
    "previous_n_Domestic dog",
    "previous_n_livestock",
    "previous_n_wildlife",
    "previous_n_Not vaccinated",
    "previous_n_Vaccinated",
    "previous_dog_pop",
    "previous_vax_coverage",
    "month"
]

categorical_features = ["Ward"]

X = model_data[numeric_features + categorical_features]
y = model_data["suspected_cases"]

# 2. Split data chronologically
periods = sorted(model_data["period"].unique())

split_index = int(len(periods) * 0.8)

training_periods = periods[:split_index]
testing_periods = periods[split_index:]

train_mask = model_data["period"].isin(training_periods)
test_mask = model_data["period"].isin(testing_periods)

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 3. Prepare the input variables
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "ward",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# 4. Define machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=8,
        min_samples_leaf=2
    )
}

# 5. Train and evaluate each model
results = []

trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    # Case counts cannot be negative
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = pipeline

    print("\n", name)
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2:", round(r2, 3))

# 6. Evaluate the previous-month baseline
baseline_predictions = np.maximum(
    X_test["previous_suspected_cases"].to_numpy(),
    0
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\nPrevious-month baseline MAE:",
      round(baseline_mae, 3))

# 7. Save model comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\n========== STEP 6 COMPLETED ==========")


# =====================================================
# STEP 7: PREDICTION ANALYSIS AND VISUALISATION
# =====================================================

import matplotlib.pyplot as plt

print("\n========== STEP 7: PREDICTION ANALYSIS ==========")

# Generate Random Forest predictions
rf_predictions = trained_models["Random Forest"].predict(X_test)

# Prevent negative predicted case counts
rf_predictions = np.maximum(rf_predictions, 0)

# Create a table of actual and predicted cases
prediction_results = model_data.loc[
    test_mask, ["Ward", "period"]
].copy()

prediction_results["Actual_Cases"] = y_test
prediction_results["Predicted_Cases"] = rf_predictions

prediction_results["Prediction_Error"] = (
    prediction_results["Actual_Cases"]
    - prediction_results["Predicted_Cases"]
)

print("\nACTUAL VS PREDICTED CASES")
print(prediction_results.head(15).to_string(index=False))

# Save prediction results
prediction_results.to_csv(
    "outputs/random_forest_predictions.csv",
    index=False
)

# Create actual vs predicted graph
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    rf_predictions,
    alpha=0.7
)

# Reference line showing perfect predictions
maximum = max(y_test.max(), rf_predictions.max())

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--"
)

plt.xlabel("Actual Suspected Cases")
plt.ylabel("Predicted Suspected Cases")
plt.title("Actual vs Predicted Rabies Cases - Random Forest")

plt.tight_layout()

plt.savefig(
    "outputs/actual_vs_predicted.png",
    dpi=300
)

plt.show()

print("\nSaved prediction table and graph successfully!")

print("\n========== STEP 7 COMPLETED ==========")


# =====================================================
# STEP 8: TEST POISSON REGRESSION
# =====================================================

from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n========== STEP 8: POISSON REGRESSION ==========")

# Prepare numerical variables with scaling
poisson_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "ward",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Define Poisson Regression
poisson_model = Pipeline([
    ("preprocessing", poisson_preprocessor),
    ("model", PoissonRegressor(
        alpha=1.0,
        max_iter=1000
    ))
])

# Train the model
poisson_model.fit(X_train, y_train)

# Generate predictions
poisson_predictions = poisson_model.predict(X_test)

# Calculate evaluation metrics
poisson_mae = mean_absolute_error(
    y_test, poisson_predictions
)

poisson_rmse = np.sqrt(
    mean_squared_error(y_test, poisson_predictions)
)

poisson_r2 = r2_score(
    y_test, poisson_predictions
)

print("\nPOISSON REGRESSION RESULTS")
print("MAE:", round(poisson_mae, 3))
print("RMSE:", round(poisson_rmse, 3))
print("R2:", round(poisson_r2, 3))

# Compare all three models
comparison = pd.DataFrame([
    {
        "Model": "Linear Regression",
        "MAE": 2.384787,
        "RMSE": 3.774381,
        "R2": 0.006308
    },
    {
        "Model": "Random Forest",
        "MAE": 2.385182,
        "RMSE": 3.701405,
        "R2": 0.044362
    },
    {
        "Model": "Poisson Regression",
        "MAE": poisson_mae,
        "RMSE": poisson_rmse,
        "R2": poisson_r2
    }
])

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "outputs/final_model_comparison.csv",
    index=False
)

print("\nSaved: outputs/final_model_comparison.csv")

print("\n========== STEP 8 COMPLETED ==========")


# =====================================================
# STEP 9: MODEL PERFORMANCE COMPARISON GRAPH
# =====================================================

import matplotlib.pyplot as plt
import numpy as np

print("\n========== STEP 9: MODEL COMPARISON GRAPH ==========")

comparison = pd.read_csv(
    "outputs/final_model_comparison.csv"
)

# Prepare graph
x = np.arange(len(comparison))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(
    x - width/2,
    comparison["MAE"],
    width,
    label="MAE"
)

plt.bar(
    x + width/2,
    comparison["RMSE"],
    width,
    label="RMSE"
)

plt.xticks(
    x,
    comparison["Model"],
    rotation=15
)

plt.ylabel("Prediction Error")
plt.title("Comparison of Machine Learning Model Performance")
plt.legend()

plt.tight_layout()

plt.savefig(
    "outputs/model_performance_comparison.png",
    dpi=300
)

plt.show()

print("Model comparison graph saved successfully!")
print("\n========== STEP 9 COMPLETED ==========")


# =====================================================
# STEP 10: RANDOM FOREST FEATURE IMPORTANCE
# =====================================================

print("\n========== STEP 10: FEATURE IMPORTANCE ==========")

# Retrieve the trained Random Forest model
rf_pipeline = trained_models["Random Forest"]

# Get the preprocessing and Random Forest components
preprocessor = rf_pipeline.named_steps["preprocessing"]
rf_model = rf_pipeline.named_steps["model"]

# Retrieve feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Retrieve feature importance scores
importance_values = rf_model.feature_importances_

# Create a feature importance table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort from most important to least important
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RANKING")
print(importance_df.head(15).to_string(index=False))

# Save results
importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# Plot the top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Input Variables")
plt.title("Top 15 Features in Rabies Outbreak Prediction")

plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance graph saved successfully!")
print("\n========== STEP 10 COMPLETED ==========")


# =====================================================
# STEP 11: FINAL MODEL EVALUATION
# =====================================================

print("\n========== STEP 11: FINAL EVALUATION ==========")

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

evaluation_results = []
all_predictions = model_data.loc[
    test_mask, ["Ward", "period"]
].copy()

all_predictions["Actual_Cases"] = y_test

for model_name in [
    "Linear Regression",
    "Random Forest"
]:
    predictions = trained_models[model_name].predict(X_test)
    predictions = np.maximum(predictions, 0)

    all_predictions[
        model_name.replace(" ", "_") + "_Prediction"
    ] = predictions

    evaluation_results.append({
        "Model": model_name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    })

# Evaluate Poisson Regression
poisson_predictions = poisson_model.predict(X_test)

all_predictions["Poisson_Prediction"] = poisson_predictions

evaluation_results.append({
    "Model": "Poisson Regression",
    "MAE": mean_absolute_error(y_test, poisson_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, poisson_predictions)),
    "R2": r2_score(y_test, poisson_predictions)
})

# Evaluate previous-month baseline
baseline_predictions = np.maximum(
    X_test["previous_suspected_cases"].to_numpy(), 0
)

evaluation_results.append({
    "Model": "Previous-month baseline",
    "MAE": mean_absolute_error(y_test, baseline_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test, baseline_predictions)),
    "R2": r2_score(y_test, baseline_predictions)
})

final_evaluation = pd.DataFrame(evaluation_results)

final_evaluation.to_csv(
    "outputs/step11_final_evaluation.csv",
    index=False
)

all_predictions.to_csv(
    "outputs/all_model_predictions.csv",
    index=False
)

print("\nFINAL MODEL EVALUATION")
print(final_evaluation.round(3).to_string(index=False))

print("\nPrediction records:", len(all_predictions))
print("Saved final evaluation and predictions.")

print("\n========== STEP 11 COMPLETED ==========")


# =====================================================
# STEP 12: ORGANISE FINAL REPORT MATERIALS
# =====================================================

import shutil
from pathlib import Path

print("\n========== STEP 12: ORGANISING OUTPUTS ==========")

report_folder = Path("report_assets")
report_folder.mkdir(exist_ok=True)

files_to_copy = [
    "figures/01_case_distribution.png",
    "figures/02_monthly_outbreak_trend.png",
    "figures/03_ward_records.png",
    "figures/04_vaccination_vs_cases.png",
    "outputs/actual_vs_predicted.png",
    "outputs/model_performance_comparison.png",
    "outputs/feature_importance.png",
    "outputs/step11_final_evaluation.csv",
    "outputs/all_model_predictions.csv",
    "outputs/feature_importance.csv"
]

copied = []
missing = []

for file_name in files_to_copy:
    source = Path(file_name)

    if source.exists():
        destination = report_folder / source.name
        shutil.copy2(source, destination)
        copied.append(source.name)
    else:
        missing.append(file_name)

print("\nFILES COPIED:")
for file_name in copied:
    print(file_name)

print("\nFILES NOT FOUND:")
for file_name in missing:
    print(file_name)

print("\nTotal files copied:", len(copied))

print("\n========== STEP 12 COMPLETED ==========")

# =====================================================
# STEP 13: DATASET COMPARISON
# =====================================================

print("\n========== STEP 13: DATASET COMPARISON ==========")

comparison_data = pd.DataFrame([
    {
        "Dataset": "Selected rabies ML dataset",
        "Geographic coverage": "Tanzania",
        "Main data": "Animal, patient and ward-month outbreak records",
        "Potential application": "Diagnosis and outbreak prediction",
        "Relevance": "Directly supports next-month case prediction"
    },
    {
        "Dataset": "Southeast Tanzania rabies reservoir dataset",
        "Geographic coverage": "Lindi and Mtwara, Tanzania",
        "Main data": "Animal bites, animal cases and transmission information",
        "Potential application": "Rabies reservoir and transmission analysis",
        "Relevance": "Useful for studying animal-related transmission patterns"
    },
    {
        "Dataset": "Historical Kenya rabies surveillance data",
        "Geographic coverage": "Kenya",
        "Main data": "Historical rabies surveillance records",
        "Potential application": "Long-term rabies trends",
        "Relevance": "Provides a historical surveillance comparison"
    }
])

comparison_data.to_csv(
    "outputs/dataset_comparison.csv",
    index=False
)

# Create a Markdown version
comparison_data.to_markdown(
    "outputs/dataset_comparison.md",
    index=False
)

print("\nDATASET COMPARISON")
print(comparison_data.to_string(index=False))

print("\nSaved dataset comparison files.")

print("\n========== STEP 13 COMPLETED ==========")

# ============================================================
# STEP 14: GENERATE FINAL DSAIL RESEARCH REPORT (PDF)
# ============================================================

import os
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    Table, TableStyle, PageBreak, KeepTogether
)

# ------------------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------------------

OUTPUT_PDF = "DSAIL_Rabies_Report.pdf"

ASSET_DIR = "report_assets"
OUTPUT_DIR = "outputs"

# ------------------------------------------------------------
# 2. STUDENT DETAILS
# ------------------------------------------------------------

STUDENT_NAME = "Victor Wahome Murimi"
REG_NUMBER = "E031-01-1442/2023"
COURSE = (
    "Bachelor of Science in Geomatics Engineering "
    "and Geospatial Information Systems"
)
INSTITUTION = "Dedan Kimathi University of Technology"

PROJECT_TITLE = (
    "Exploratory Machine Learning for Predicting "
    "Monthly Suspected Rabies Cases Using Historical "
    "Surveillance Data"
)

# ------------------------------------------------------------
# 3. LOAD RESULTS
# ------------------------------------------------------------

evaluation = pd.read_csv(
    os.path.join(OUTPUT_DIR, "step11_final_evaluation.csv")
)

comparison = pd.read_csv(
    os.path.join(OUTPUT_DIR, "dataset_comparison.csv")
)

outbreak = pd.read_csv(
    os.path.join("data", "encoded_outbreak.csv")
)

# ------------------------------------------------------------
# 4. REPORT STYLES
# ------------------------------------------------------------

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportTitle",
    parent=styles["Title"],
    fontSize=16,
    leading=19,
    alignment=1,
    spaceAfter=7
))

styles.add(ParagraphStyle(
    name="StudentDetails",
    parent=styles["Normal"],
    fontSize=8,
    leading=11,
    alignment=1,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="SectionHeading",
    parent=styles["Heading2"],
    fontSize=10,
    leading=12,
    spaceBefore=5,
    spaceAfter=3
))

styles.add(ParagraphStyle(
    name="BodySmall",
    parent=styles["BodyText"],
    fontSize=8,
    leading=10,
    spaceAfter=4
))

styles.add(ParagraphStyle(
    name="CaptionSmall",
    parent=styles["Normal"],
    fontSize=7,
    leading=8,
    alignment=1
))

# ------------------------------------------------------------
# 5. CREATE PDF DOCUMENT
# ------------------------------------------------------------

doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=A4,
    rightMargin=13*mm,
    leftMargin=13*mm,
    topMargin=11*mm,
    bottomMargin=13*mm
)

story = []

# ------------------------------------------------------------
# 6. IMAGE HELPER
# ------------------------------------------------------------

def add_figure(filename, caption, width, height):

    path = os.path.join(ASSET_DIR, filename)

    if not os.path.exists(path):
        print("WARNING: Image not found:", path)
        return

    img = Image(path, width=width, height=height)

    story.append(
        KeepTogether([
            img,
            Paragraph(caption, styles["CaptionSmall"])
        ])
    )


# ============================================================
# PAGE 1: INTRODUCTION AND EXPLORATORY DATA ANALYSIS
# ============================================================

story.append(
    Paragraph(PROJECT_TITLE, styles["ReportTitle"])
)

# STUDENT DETAILS
student_details = (
    f"<b>Name:</b> {STUDENT_NAME} &nbsp;&nbsp; "
    f"<b>Registration Number:</b> {REG_NUMBER}<br/>"
    f"<b>Course:</b> {COURSE}<br/>"
    f"<b>Institution:</b> {INSTITUTION}"
)

story.append(
    Paragraph(student_details, styles["StudentDetails"])
)

story.append(Paragraph(
    "1. Introduction",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "Rabies is a zoonotic disease affecting both animals and humans. "
    "Monitoring historical outbreak patterns can help veterinary and "
    "public health authorities understand how suspected cases change "
    "over time. This study explores whether machine learning can use "
    "historical surveillance information to estimate monthly suspected "
    "rabies cases in different wards.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "2. Dataset Description",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The selected dataset is from a Lacuna Fund-supported rabies "
    "research project in Tanzania. It was obtained from the Zenodo "
    "record titled 'Machine Learning Dataset for Rabies Diagnosis "
    "and Outbreak Prediction'. The downloaded files include animal, "
    "patient and outbreak records, together with metadata. The outbreak "
    "file contains 1,019 ward-month observations covering January 2002 "
    "to August 2022 across 27 wards. The dataset catalogue describes "
    "1,018 outbreak observations; the downloaded file contained "
    "1,019 records.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "3. Exploratory Data Analysis",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The analysis showed that suspected cases were unevenly distributed. "
    "There were 1,840 suspected cases across the 1,019 records, with "
    "a mean of approximately 1.81 cases per ward-month. A total of "
    "336 records reported zero suspected cases. The number of records "
    "also varied considerably between wards. Vaccination-related "
    "variables were explored, but their observed relationships with "
    "suspected cases should not be interpreted as causal effects.",
    styles["BodySmall"]
))

# Four EDA graphs in a 2x2 grid
eda_images = [
    ("01_case_distribution.png", "Distribution of suspected cases"),
    ("02_monthly_outbreak_trend.png", "Monthly suspected-case trend"),
    ("03_ward_records.png", "Records across wards"),
    ("04_vaccination_vs_cases.png", "Vaccination coverage and suspected cases")
]

eda_cells = []

for filename, caption in eda_images:

    path = os.path.join(ASSET_DIR, filename)

    if os.path.exists(path):
        img = Image(path, width=82*mm, height=43*mm)

        cell = [
            img,
            Paragraph(caption, styles["CaptionSmall"])
        ]

        eda_cells.append(cell)

    else:
        print("WARNING: Missing image:", filename)

if len(eda_cells) == 4:

    graph_table = Table(
        [
            [eda_cells[0], eda_cells[1]],
            [eda_cells[2], eda_cells[3]]
        ],
        colWidths=[87*mm, 87*mm]
    )

    graph_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))

    story.append(graph_table)


# ============================================================
# PAGE 2: METHODOLOGY AND MODEL RESULTS
# ============================================================

story.append(PageBreak())

story.append(Paragraph(
    "4. Methodology",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The outbreak records were cleaned by removing an unnecessary "
    "index column and extracting dates from the ward-month identifier. "
    "The records were sorted by ward and date. Previous-month "
    "observations were used to create lagged features, including "
    "previous suspected cases, livestock counts, domestic dog counts "
    "and vaccination-related variables. Records without a valid "
    "immediately preceding month were excluded, leaving 490 usable "
    "observations.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "The data was divided chronologically into 430 training records "
    "and 60 testing records. Linear Regression, Random Forest and "
    "Poisson Regression were trained and evaluated. A previous-month "
    "prediction baseline was also included for comparison. The "
    "contemporaneous n_Killed variable was excluded because it "
    "frequently matched the target and could introduce data leakage.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "5. Model Performance",
    styles["SectionHeading"]
))

# Evaluation table
table_data = [
    ["Model", "MAE", "RMSE", "R²"]
]

for _, row in evaluation.iterrows():

    table_data.append([
        str(row["Model"]),
        f'{row["MAE"]:.3f}',
        f'{row["RMSE"]:.3f}',
        f'{row["R2"]:.3f}'
    ])

model_table = Table(
    table_data,
    colWidths=[75*mm, 25*mm, 25*mm, 25*mm]
)

model_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B53")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 7),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))

story.append(model_table)

story.append(Spacer(1, 4))

story.append(Paragraph(
    "Random Forest achieved the lowest RMSE (3.701) and the highest "
    "R² (0.044). Linear Regression had a marginally lower MAE "
    "(2.385). All three machine learning models performed better "
    "than the previous-month baseline on this test split. However, "
    "the low R² values indicate limited predictive performance.",
    styles["BodySmall"]
))

# Two performance graphs
performance_cells = []

performance_images = [
    ("actual_vs_predicted.png", "Actual versus predicted cases"),
    ("model_performance_comparison.png", "Model performance comparison")
]

for filename, caption in performance_images:

    path = os.path.join(ASSET_DIR, filename)

    if os.path.exists(path):

        performance_cells.append([
            Image(path, width=82*mm, height=48*mm),
            Paragraph(caption, styles["CaptionSmall"])
        ])

    else:
        print("WARNING: Missing image:", filename)

if len(performance_cells) == 2:

    performance_table = Table(
        [[performance_cells[0], performance_cells[1]]],
        colWidths=[87*mm, 87*mm]
    )

    performance_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))

    story.append(performance_table)

# Feature importance graph
add_figure(
    "feature_importance.png",
    "Random Forest feature importance",
    105*mm,
    55*mm
)


# ============================================================
# PAGE 3: DATASET COMPARISON, MOTIVATION AND CONCLUSION
# ============================================================

story.append(PageBreak())

story.append(Paragraph(
    "6. Motivation and Dataset Selection",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The dataset was selected because rabies surveillance is an "
    "important public health and veterinary concern, and the data "
    "contains historical ward-level outbreak observations suitable "
    "for investigating changes in suspected cases over time. Its "
    "combination of temporal, geographic, livestock and vaccination-"
    "related variables made it relevant to the proposed prediction "
    "experiment. The availability of multiple related data files "
    "also provided an opportunity to explore the wider research "
    "dataset.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "7. Comparison with Similar Datasets",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The selected dataset was considered alongside other rabies "
    "surveillance and research datasets. The comparison focused on "
    "geographic coverage, available information and suitability "
    "for the intended analysis.",
    styles["BodySmall"]
))

# Dataset comparison table
# Dataset comparison table - improved formatting

from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_LEFT

comparison_data = []

# Header row
header = [
    Paragraph(
        f"<b>{str(col)}</b>",
        ParagraphStyle(
            "TableHeader",
            parent=styles["BodySmall"],
            textColor=colors.white,
            fontSize=7,
            leading=9
        )
    )
    for col in comparison.columns
]

comparison_data.append(header)

# Data rows with automatic text wrapping
for _, row in comparison.iterrows():

    formatted_row = []

    for value in row.tolist():

        cell_text = str(value)

        formatted_row.append(
            Paragraph(
                cell_text,
                ParagraphStyle(
                    "TableCell",
                    parent=styles["BodySmall"],
                    fontSize=7,
                    leading=9,
                    alignment=TA_LEFT,
                    wordWrap="CJK"
                )
            )
        )

    comparison_data.append(formatted_row)

# Fit columns to the page without stretching them
num_columns = len(comparison.columns)

if num_columns == 3:
    column_widths = [55*mm, 40*mm, 75*mm]
elif num_columns == 2:
    column_widths = [75*mm, 95*mm]
else:
    column_widths = [170*mm / num_columns] * num_columns

comparison_table = Table(
    comparison_data,
    colWidths=column_widths,
    repeatRows=1,
    hAlign="LEFT"
)

comparison_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B53")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2CC")),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 5),
    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ("TOPPADDING", (0, 0), (-1, -1), 6),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1),
     [colors.white, colors.HexColor("#F2F5F8")]),
]))

story.append(comparison_table)

story.append(Spacer(1, 5))

story.append(Paragraph(
    "The selected dataset was preferable for this particular "
    "experiment because its ward-month structure and historical "
    "outbreak variables allowed the creation of previous-month "
    "features and a chronological model evaluation. The comparison "
    "is based on dataset descriptions; the alternative datasets "
    "were not independently tested using the same models.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "8. Limitations",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "The modelling dataset was relatively small after temporal "
    "filtering. Missing months and missing values reduced the "
    "available observations. The models also struggled to estimate "
    "large outbreaks and tended to produce predictions closer to "
    "the average. The results should therefore be treated as "
    "exploratory rather than as a reliable operational forecasting "
    "system. Further work would require improved data coverage, "
    "additional validation and investigation of variable definitions.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "9. Conclusion",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "This study demonstrated an exploratory machine learning "
    "workflow for analysing historical suspected rabies cases and "
    "testing monthly case prediction. Random Forest performed "
    "marginally better overall in the selected test evaluation, "
    "although its predictive power remained limited. The findings "
    "provide a starting point for further research into outbreak "
    "surveillance and could eventually inform veterinary resource "
    "planning and vaccination efforts. A complete vaccine allocation "
    "system was not developed in this study.",
    styles["BodySmall"]
))

story.append(Paragraph(
    "10. References",
    styles["SectionHeading"]
))

story.append(Paragraph(
    "Asa Emmanuel et al. (2023). Machine Learning Dataset for Rabies "
    "Diagnosis and Outbreak Prediction. Zenodo. "
    "https://zenodo.org/records/10068758",
    styles["BodySmall"]
))

story.append(Paragraph(
    "Ifakara Health Institute. Establishment of machine learning "
    "datasets for better healthcare outcomes: A focus on rabies.",
    styles["BodySmall"]
))


# ============================================================
# 7. PAGE NUMBERING
# ============================================================

def add_page_number(canvas, doc):

    canvas.saveState()

    canvas.setFont("Helvetica", 8)

    canvas.drawCentredString(
        A4[0] / 2,
        7*mm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# ============================================================
# 8. BUILD FINAL PDF
# ============================================================

doc.build(
    story,
    onFirstPage=add_page_number,
    onLaterPages=add_page_number
)

print("\n======================================")
print("STEP 14 COMPLETED")
print("======================================")
print("PDF generated:", OUTPUT_PDF)
print("Student:", STUDENT_NAME)
print("Registration:", REG_NUMBER)
print("Course:", COURSE)
print("Institution:", INSTITUTION)
print("======================================")
