# Credit-Card-Fraud-Detection-System-
Developed an end-to-end detection pipeline using Near Miss under-sampling and Random Forest ensembles to identify high-risk transactions within imbalanced financial datasets.

# 💳 Credit Card Fraud Detection

An end-to-end Machine Learning classification project that detects fraudulent credit card transactions under **extreme class imbalance** (less than 0.2% fraud)[cite: 1]. The pipeline covers data cleaning, feature scaling, multiple resampling strategies (Random Undersampling & SMOTE), model benchmarking, and model serialization for inference[cite: 1].

---

## 📌 Problem Statement

Credit card fraud results in significant financial losses every year, yet fraudulent transactions represent a tiny fraction of total card activity[cite: 1]. In this dataset of **284,807 transactions**, only **492 (0.17%)** are fraudulent (and **473** after removing duplicates)[cite: 1]. Standard models optimized for **accuracy** fail completely on this problem by predicting the majority class.

This project builds a reliable binary classification pipeline focused on **Precision, Recall, and F1-Score** rather than accuracy alone[cite: 1].

---

## 📊 Dataset Overview

* **Total Records (Raw):** 284,807 rows × 31 columns[cite: 1]
* **Total Records (After Deduplication):** 275,663 rows × 30 columns (excluding `Time`)[cite: 1]
* **Missing Values:** None[cite: 1]
* **Features:**
  * `V1` – `V28`: Anonymized numerical features obtained via PCA transformation[cite: 1].
  * `Amount`: Transaction amount (standardized using `StandardScaler`)[cite: 1].
  * `Time`: Seconds elapsed between each transaction and the first transaction (dropped prior to modeling)[cite: 1].
* **Target (`Class`):**
  * `0` — Normal Transaction[cite: 1]
  * `1` — Fraudulent Transaction[cite: 1]

---

## 🛠️ Tech Stack

* **Language:** Python 3.12[cite: 1]
* **Data Manipulation:** Pandas, NumPy[cite: 1]
* **Visualization:** Matplotlib, Seaborn[cite: 1]
* **Machine Learning & Preprocessing:** Scikit-learn (`StandardScaler`, `train_test_split`, `LogisticRegression`, `DecisionTreeClassifier`)[cite: 1]
* **Imbalanced Data Handling:** Imbalanced-learn (`SMOTE`)[cite: 1]
* **Model Serialization:** Joblib[cite: 1]

---

## ⚙️ Project Workflow

1. **Exploratory Data Analysis (EDA):** Checked dataset shape, data types, null values, and visualized the severe class imbalance using Seaborn count plots[cite: 1].
2. **Data Preprocessing:**
   * Standardized the `Amount` feature using `StandardScaler` so it matches the scale of the PCA components (`V1`–`V28`)[cite: 1].
   * Dropped the `Time` column[cite: 1].
   * Removed duplicate transactions (`drop_duplicates()`) to prevent overfitting and data leakage[cite: 1].
3. **Handling Class Imbalance:**
   * **Baseline:** Trained directly on the raw imbalanced dataset[cite: 1].
   * **Random Undersampling:** Sampled 473 normal transactions to pair with the 492 fraud cases (balanced dataset of 965 rows)[cite: 1].
   * **SMOTE (Oversampling):** Generated synthetic minority class examples to balance the dataset (284,315 normal vs. 284,315 fraud)[cite: 1].
4. **Model Training & Evaluation:** Benchmarked Logistic Regression and Decision Tree Classifier across all three strategies using **Accuracy, Precision, Recall, and F1-Score**[cite: 1].
5. **Model Serialization & Inference:** Saved the trained Decision Tree model using `joblib` as `credit_card_model.pkl` and validated predictions on sample transaction inputs[cite: 1].

---

## 📈 Model Performance Summary

| Sampling Strategy | Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Raw (Imbalanced)** | Logistic Regression | 0.9986 | 0.6154 | 0.5714 | 0.5926 |
| **Raw (Imbalanced)** | Decision Tree | 0.9991 | 0.7143 | 0.7653 | 0.7389 |
| **Undersampling** | Logistic Regression | 0.9119 | 0.9479 | 0.8835 | 0.9146 |
| **Undersampling** | Decision Tree | 0.8912 | 0.9184 | 0.8738 | 0.8955 |
| **SMOTE (Oversampling)** | Logistic Regression | 0.9734 | 0.9826 | 0.9640 | 0.9732 |
| **SMOTE (Oversampling)** | **Decision Tree** | **0.9985** | **0.9977** | **0.9993** | **0.9985** |

*(Metrics recorded directly from `CreditCardFraudDetectionProject.ipynb` test splits[cite: 1].)*

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/kartik9b/](https://github.com/kartik9b/)<your-repo-name>.git
   cd <your-repo-name>
