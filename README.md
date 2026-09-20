# 🏥 Health Disparity Analysis: Predicting Diabetes Risk with Fairness Auditing

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7-green)
![SHAP](https://img.shields.io/badge/SHAP-0.42-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📌 Project Overview

This project applies machine learning to predict diabetes risk using the CDC's Behavioral Risk Factor Surveillance System (BRFSS) dataset — and goes beyond standard modeling by conducting a **subgroup fairness audit** to identify disparities in model performance across income, education, age, and sex groups.

The goal is not just to build an accurate model, but to ask: *does the model work equally well for everyone?* This health equity lens makes the analysis directly relevant to public health policy, clinical decision support, and responsible AI in healthcare.

---

## 🎯 Key Questions

1. What behavioral and demographic factors are most predictive of diabetes risk?
2. How accurately can we identify at-risk individuals using population survey data?
3. Does model performance vary across socioeconomic and demographic subgroups?
4. What policy interventions do the findings suggest?

---

## 📊 Dataset

| Property | Details |
|---|---|
| **Source** | CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 |
| **Kaggle** | [diabetes-health-indicators-dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) |
| **Rows** | ~253,000 respondents |
| **Features** | 21 behavioral, clinical, and demographic variables |
| **Target** | Diabetes diagnosis (binary: 0 = No, 1 = Yes) |
| **Class Balance** | ~86% No Diabetes / ~14% Diabetes (imbalanced) |

### Key Features
- **Clinical:** BMI, High Blood Pressure, High Cholesterol, Stroke, Heart Disease
- **Behavioral:** Physical Activity, Smoking, Alcohol Consumption, Diet
- **Socioeconomic:** Income, Education Level, Healthcare Access
- **Demographic:** Age Group, Sex

---

## 🔬 Methodology

```
Raw Data → EDA → Preprocessing → Modeling → Interpretation → Fairness Audit
```

### 1. Exploratory Data Analysis
- Distribution analysis of all features
- Health disparity visualization across income, education, and age groups
- Correlation analysis and class imbalance assessment

### 2. Preprocessing
- Duplicate removal and missing value imputation
- BMI outlier capping (99th percentile)
- Feature engineering: BMI category, risk score, healthy lifestyle score, socioeconomic vulnerability flag
- Stratified 80/20 train/test split
- StandardScaler on continuous features (fit on train only — no data leakage)
- SMOTE oversampling applied to training set only

### 3. Modeling
Three models trained and compared:

| Model | Why Included |
|---|---|
| Logistic Regression | Interpretable baseline, clinically familiar |
| Random Forest | Handles nonlinearity, robust feature importance |
| XGBoost | High performance, industry standard |

**Primary metric: AUC-ROC** — chosen over accuracy due to class imbalance.  
**Secondary metric: Recall** — minimizing false negatives is critical in health risk screening.

### 4. Interpretation (SHAP)
- Global feature importance (mean absolute SHAP)
- Beeswarm plot showing direction of feature effects
- Dependence plots for key features (BMI, General Health)
- Individual prediction explanations

### 5. Fairness Audit
Model performance evaluated separately across:
- Income groups (8 levels)
- Education levels (6 levels)
- Sex (Male / Female)

Metrics reported per subgroup: AUC-ROC, Recall, Precision, F1

---

## 📈 Results

### Model Performance (Test Set)

| Model | AUC-ROC | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression | — | — | — | — |
| Random Forest | — | — | — | — |
| XGBoost | — | — | — | — |

> *Results populated after running the notebooks.*

### Top Predictors (SHAP)
1. General Health Status
2. BMI
3. High Blood Pressure
4. Age Group
5. Physical Activity
6. Income Level

### Key Fairness Finding
> Model recall is lower for lower-income groups — meaning the model misses more true diabetics among already-vulnerable populations. This highlights the risk of deploying ML models in healthcare without subgroup evaluation.

---

## 🗂️ Project Structure

```
health-disparity-analysis/
│
├── data/
│   ├── diabetes_binary_health_indicators_BRFSS2015.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_test.csv
│       └── scaler.pkl
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_interpretation.ipynb
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── best_model.pkl
│
├── reports/
│   ├── 01_target_distribution.png
│   ├── 02_continuous_distributions.png
│   ├── 03_disparities_socioeconomic.png
│   ├── 04_disparities_age.png
│   ├── 05_correlation_heatmap.png
│   ├── 06_feature_prevalence.png
│   ├── 07_outliers.png
│   ├── 08_smote_balance.png
│   ├── 09_cross_validation.png
│   ├── 10_roc_pr_curves.png
│   ├── 11_confusion_matrices.png
│   ├── 12_feature_importance.png
│   ├── 13_shap_bar.png
│   ├── 14_shap_beeswarm.png
│   ├── 15_shap_dependence_bmi.png
│   ├── 16_shap_individual.png
│   └── 17_fairness_audit.png
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Reproduction

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/health-disparity-analysis.git
cd health-disparity-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
Download from [Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and place in `data/`.

### 4. Run Notebooks in Order
```bash
jupyter notebook
```
Run notebooks in sequence: `01_EDA` → `02_preprocessing` → `03_modeling` → `04_interpretation`

---

## 🧰 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10 |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Machine Learning | scikit-learn, xgboost |
| Imbalanced Data | imbalanced-learn (SMOTE) |
| Interpretability | SHAP |
| Environment | Jupyter Notebook, Anaconda |

---

## 💡 Policy Recommendations

Based on the analysis findings:

1. **Targeted screening** for low-income and low-education groups where model recall is lowest
2. **BMI and blood pressure management** as primary clinical intervention targets
3. **Physical activity programs** — identified as a strong protective factor
4. **Threshold adjustment per subgroup** to equalize recall across demographic groups
5. **Model retraining with fairness constraints** if recall gap exceeds 10% across subgroups

---

## 👤 Author

**Nabil**  
Ph.D. in Operations Research (Stochastic Optimization)  
Research Analyst | Data Science Practitioner  
📍 Cypress, Texas

*Interests: Biostatistics, Health Analytics, Responsible AI, Stochastic Modeling*

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [CDC BRFSS](https://www.cdc.gov/brfss) for the public health surveillance data
- [Alex Teboul](https://www.kaggle.com/alexteboul) for the cleaned Kaggle dataset
- [SHAP](https://github.com/slundberg/shap) library for model interpretability
