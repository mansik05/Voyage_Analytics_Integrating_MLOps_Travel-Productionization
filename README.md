# Gender Classification & Missing Value Imputation

This module is part of the **Voyage Analytics** pipeline. It addresses missing demographic data by classifying and imputing missing gender labels (`none`) in the `users.csv` dataset using machine learning.

---

## 📌 Problem Overview

The original user dataset contains **1,340** records with a significant number of missing gender entries:
* **Male:** 452
* **Female:** 448
* **None (Missing):** 440 (~32.8% missing)

Rather than dropping records or applying simple mode imputation, this module trains a natural language and demographic classification pipeline on the known entries to predict and backfill missing genders.

---

## 🛠️ Pipeline Architecture & Feature Engineering

The solution is implemented as an end-to-end `scikit-learn` `Pipeline`:

1. **Feature Extraction:**
   * **`first_name`**: Extracted from full name, normalized to lowercase, and vectorized using **`TfidfVectorizer`** (`analyzer='char_wb'`, `ngram_range=(2, 4)`) to capture sub-word gender patterns.
   * **`company`**: Encoded using **`OneHotEncoder`** (`handle_unknown='ignore'`).
   * **`age`**: Scaled using **`StandardScaler`**.
2. **Classifier:**
   * **`LogisticRegression`** (`max_iter=1000`, `random_state=42`).

---

## 📊 Model Performance

Evaluated on an 80/20 stratified hold-out test set (180 samples):

* **Overall Accuracy:** `85.56%`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Female (0)** | 0.87 | 0.83 | 0.85 | 90 |
| **Male (1)** | 0.84 | 0.88 | 0.86 | 90 |
| **Macro / Weighted Avg** | **0.86** | **0.86** | **0.86** | **180** |

---

## 📦 Imputation Results

After predicting labels for the 440 records where `gender == 'none'`:
* **Final Female Count:** 678
* **Final Male Count:** 662
* **Remaining Missing Values:** 0

---

## 📂 Key Artifacts

* `gender_classification.ipynb`: Complete notebook covering data exploration, preprocessing, model evaluation, and imputation.
* `users_cleaned.csv`: Output dataset with 100% of missing gender values resolved.
* `gender_predictor.joblib`: Exported `Pipeline` artifact containing the fitted preprocessor and classifier.

---

## 🚀 Usage

To reproduce the predictions or inspect the workflow:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt

2. Open and run all cells in gender_classification.ipynb or load the serialized pipeline:
   ```bash
   import joblib
   import pandas as pd

   model = joblib.load('gender_predictor.joblib')
   sample = pd.DataFrame([{
    'first_name': 'roy',
    'company': '4You',
    'age': 21
   }])
   # Returns 0 (female) or 1 (male)
   prediction = model.predict(sample)
---
