# Customer Churn Prediction using Random Forest & SMOTE

A machine learning project that predicts customer churn using a **Random Forest Classifier**, hyperparameter tuning, and **SMOTE** (Synthetic Minority Oversampling Technique) to address class imbalance.

---

## Dataset Overview

* **Source:** `customer_churn.csv` (7,043 rows × 21 columns)
* **Target Variable:** `Churn` (`0` = No, `1` = Yes)
* **Features:** Demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), account details (`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`), and subscribed services (`PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, etc.).
* **Class Distribution:** Imbalanced — `5,163` non-churners vs. `1,869` churners (after cleaning).

---

## Project Workflow

1. **Data Exploration & Cleaning**
   * Checked for null values and duplicate records.
   * Visualized numerical features with boxplots (noting Random Forest's robustness to outliers).
   * Converted `TotalCharges` from string (`object`) to numeric using `pd.to_numeric(..., errors="coerce")`, identifying and dropping 11 invalid/missing rows (final dataset: **7,032 rows**).
   * Removed the non-predictive `customerID` column.

2. **Feature Encoding**
   * Encoded all categorical (`object`) columns into numeric format using `LabelEncoder`.

3. **Model Building & Hyperparameter Tuning**
   * Split data into **80% training** and **20% testing** sets (`random_state=42`).
   * Trained a baseline `RandomForestClassifier(n_estimators=50, random_state=23)`.
   * Evaluated `n_estimators` across a range of `50` to `650` (step `50`).
   * Set up `GridSearchCV` (`cv=3`) to tune `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `criterion`.

4. **Handling Class Imbalance (SMOTE)**
   * Applied `SMOTE(random_state=23)` exclusively on the training set, balancing the classes from `4,130 : 1,495` to `4,130 : 4,130`.
   * Retrained `RandomForestClassifier()` on the balanced dataset and evaluated on the untouched test set.

---

## Results

| Model / Experiment | Accuracy | Notes |
| --- | --- | --- |
| **Baseline Random Forest** (`n_estimators=50`) | **78.68%** | Confusion Matrix: `[[934, 99], [201, 173]]` |
| **Best `n_estimators` Loop** (`n_estimators=100`) | **79.25%** | Highest accuracy across `50–650` trees |
| **Random Forest + SMOTE** (default params) | **76.33%** | F1-score: `0.84` (Class 0), `0.56` (Class 1) |

---

## Tech Stack

* **Python 3**
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`, `imbalanced-learn` (SMOTE)
* **Environment:** Google Colab

---

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd <your-repo-name>
