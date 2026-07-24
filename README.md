# 🏦 Credit Risk Classification: Anti-Leakage Pipeline & Risk-Averse Deployment

A production-ready Machine Learning pipeline to classify customer credit risk into three categories: **Poor**, **Standard**, and **Good**. 

This repository focuses on handling longitudinal panel data, mitigating severe class imbalance, preventing data leakage via group-based validation, and deploying a risk-averse inference model.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-score-classification-shap.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)

---

## 🎯 Business & Engineering Objectives
* **Business Intent:** Assist financial institutions in accurately predicting borrower creditworthiness to minimize **Non-Performing Loans (NPL)** without rejecting qualified applicants.
* **Engineering Focus:** Build an architecture impervious to longitudinal data leakage and enforce **Risk-Averse Inference** at the deployment layer to protect against False Positives in high-risk categories.

---

## 📊 Dataset & The Data Leakage Trap
* **Source:** ~100,000 credit behavior records featuring 28 raw attributes.
* **Longitudinal Structure:** Multiple monthly records exist per customer (`Customer_ID`). Random train-test splits cause severe **Data Leakage** by letting models memorize customer identities across time periods.
* **Class Imbalance:** Target distribution is heavily skewed toward **Standard** (53%) and **Poor** (29%), leaving **Good** as a critical minority class (18%).

---

## ⚙️ Modular Engineering Pipeline

To enforce strict isolation between training and inference data, all preprocessing logic is encapsulated inside a custom Scikit-Learn transformer (`CreditScoreDataWrangler`) coupled with `ImbPipeline`:

1. **Intra-group Imputation:** Missing values (`NaN`) are imputed using forward/backward filling strictly isolated within each `Customer_ID` group.
2. **Robust Capping (Winsorization):** Numerical outliers are capped at the 1st and 99th percentiles to stabilize model training.
3. **Custom Encoding & Parsing:** Dirty string attributes (e.g., `Credit_History_Age`) are sanitized via regex extractions.
4. **Resampling in Pipeline:** `RandomOverSampler` is nested exclusively within Cross-Validation folds to prevent oversampling leakage into evaluation sets.

```python
pipeline = ImbPipeline([
    ('wrangler', CreditScoreDataWrangler()),
    ('preprocessor', ColumnTransformer(...)),
    ('sampler', RandomOverSampler(random_state=42)),
    ('classifier', XGBClassifier(n_estimators=200, random_state=42))
])
```

---

## 🛡️ Anti-Leakage Validation Strategy
* **GroupShuffleSplit:** Holds out 20% of unique `Customer_ID`s exclusively for final testing.
* **StratifiedGroupKFold:** Executes 5-fold cross-validation that locks individual customer history to single folds while preserving target class proportions.

---

## 🏆 Model Evaluation & Performance

Evaluated on 20,000 isolated test samples (Test Set):

| Algorithm | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.61 | 0.61 | 0.67 | 0.61 |
| **Random Forest** | 0.69 | 0.67 | 0.73 | 0.68 |
| **XGBoost (Best Model)** | **0.70** | **0.68** | **0.73** | **0.69** |

### Key Performance Insights
* **Minority Sensitivity:** XGBoost paired with `ImbPipeline` achieves high sensitivity on critical minority classes (**0.81 Recall for Good**, **0.76 Recall for Poor**).
* **Precision Boundary:** Reaches **83% Precision** when predicting the majority *Standard* class.

---

## 🔍 Model Interpretability (SHAP & Feature Importance)
Decision logic is audited using SHAP values and tree feature importances:
* **Primary Splitters:** Macro financial summaries (`Credit_Mix_Good`, `Credit_Mix_Standard`, `Payment_of_Min_Amount_No`) dominate tree splits over raw numerical figures.
* **Interaction Effects:** SHAP interaction values reveal non-linear relationships between `Annual_Income` and `Monthly_Inhand_Salary` that linear baselines fail to capture.

---

## 🚀 Deployment & Risk-Averse Inference Logic

The final pipeline is exported as a serialized artifact and deployed on **Streamlit Cloud**. To mitigate credit default risk resulting from False Positives in the *Good* class, an explicit **Risk-Averse Override** is executed on raw prediction probabilities:

```python
# Inference Risk Mitigator
raw_probs = model.predict_proba(X_input)[0]  # [Poor, Standard, Good]

if raw_probs[0] >= 0.35:
    final_prediction = "Poor"  # Force high-risk classification
else:
    final_prediction = class_labels[np.argmax(raw_probs)]
```

* **Interactive Demo:** [Credit Risk Classifier Web App](https://credit-score-classification-shap.streamlit.app/)

---

## 💻 How to Run Locally

1. **Clone Repository:**
   ```bash
   git clone [https://github.com/ardavv/credit-score-classification.git](https://github.com/ardavv/credit-score-classification.git)
   cd credit-score-classification
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Streamlit Application:**
   ```bash
   streamlit run app.py
   ```

4. **Run Training & Analysis Notebook:**
   ```bash
   jupyter notebook ML_CREDITSCORE_CLASSIFICATION.ipynb
   ```

---

## 👥 Development Team
* **Arya Davi Sulaiman** - 2310511064
* **Andrew J P Siagian** - 2310511068
* **Muhammad Fahmi Idrus** - 2310511079
* **Juan Carlo Binsar P** - 2310511087

*Informatics Program - Universitas Pembangunan Nasional "Veteran" Jakarta (UPNVJ)*
