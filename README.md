# Diabetes Risk Prediction Model

A machine learning prototype that predicts a patient's risk of diabetes from routine clinical measurements, intended to support (not replace) a clinician's decision about who should be offered a follow-up diagnostic test.

## Purpose

Early identification of diabetes risk allows clinicians to prioritise patients for confirmatory testing (e.g. HbA1c or fasting glucose) rather than relying on periodic screening alone. This project explores whether a simple, interpretable model can flag high-risk patients accurately enough to be useful as a decision-support tool.

**This is a screening/decision-support prototype, not a diagnostic tool**, and it has not been clinically validated. Any real-world use would require validation against clinical guidelines and regulatory review (in the UK, this would fall under MHRA's Software as a Medical Device framework; in the US, FDA).

## Dataset

[Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) — 768 patient records, 8 clinical features, binary outcome (diabetic / not diabetic).

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Score reflecting family history of diabetes |
| Age | Age in years |
| Outcome | 0 = no diabetes, 1 = diabetes |

**Known limitation:** this dataset covers a specific cohort — women of Pima Indian heritage, aged 21+ — from a historical NIH study. Patterns learned here should not be assumed to generalise to a broader or different patient population.

## Method

1. **Data cleaning** — several fields (Glucose, BloodPressure, SkinThickness, Insulin, BMI) have biologically impossible `0` values, which represent missing data rather than genuine readings. These are replaced with the column median (calculated from non-zero values only).
2. **Exploratory analysis** — feature distributions and a correlation matrix, to check the data behaves as clinically expected (Glucose, BMI and Age should separate the two outcome groups most clearly).
3. **Modelling** — two models are trained and compared:
   - **Logistic Regression** — interpretable baseline, coefficients have a direct meaning
   - **Random Forest** — typically higher accuracy, less transparent
4. **Evaluation** — models are compared on accuracy, recall, precision, and ROC-AUC, with **recall on the positive (diabetic) class prioritised** over raw accuracy. For a screening tool, missing a genuine diabetic patient (false negative) is more costly than flagging a healthy patient for an unnecessary follow-up test (false positive).
5. **Explainability** — SHAP (SHapley Additive exPlanations) values are used to show which features drove each prediction, both at the population level and for individual patients. This step matters for clinical trust — a risk score alone isn't actionable without knowing why a patient was flagged.

## Results

| Model | Accuracy | Recall (Diabetes) | Precision (Diabetes) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.500 | 0.600 | 0.813 |
| Random Forest | 0.740 | 0.722 | 0.609 | 0.823 |

Key finding: Random Forest generally achieves higher recall on diabetic patients than Logistic Regression, at some cost to interpretability — a trade-off worth stating explicitly rather than picking a "winner" on accuracy alone.

SHAP analysis confirms **Glucose and BMI as the strongest predictors**, consistent with established clinical risk factors for Type 2 diabetes.

## Repository structure

├── diabetes_risk_prediction.ipynb   # Full analysis notebook
├── README.md
└── requirements.txt

## Running this project

**Option 1 — Google Colab (no setup required):**
Open the notebook in Colab and run all cells — the dataset is loaded directly from its source URL, so no local download is needed.

**Option 2 — Locally:**

pip install -r requirements.txt
jupyter notebook diabetes_risk_prediction.ipynb

`requirements.txt`:

pandas
numpy
matplotlib
seaborn
scikit-learn
shap

## Next steps / possible extensions

- Deploy as a simple Streamlit app for interactive risk scoring
- Validate against a larger, more diverse patient dataset
- Add calibration analysis to ensure predicted probabilities are trustworthy, not just rank-ordered
- Test additional models (e.g. XGBoost) and compare against the two here

## Credits

- Dataset: National Institute of Diabetes and Digestive and Kidney Diseases, sourced via Jason Brownlee's `Datasets` GitHub repository
- Built as a portfolio project exploring interpretable ML for clinical decision support
