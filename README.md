---

## 2. Gender Classification & Missing Value Imputation

### Overview
This module addresses missing demographic data by classifying and imputing missing gender labels (`none`) in the `users.csv` dataset using machine learning. The original user dataset contains **1,340** records (**Male:** 452, **Female:** 448, **None/Missing:** 440 or ~32.8%). Rather than dropping records or applying simple mode imputation, this pipeline predicts and backfills missing genders.

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

### Pipeline Architecture & Feature Engineering
Implemented as an end-to-end `scikit-learn` `Pipeline`:
1. **Feature Extraction:**
   - **`first_name`**: Extracted from full name, normalized to lowercase, and vectorized using **`TfidfVectorizer`** (`analyzer='char_wb'`, `ngram_range=(2, 4)`) to capture sub-word gender patterns.
   - **`company`**: Encoded using **`OneHotEncoder`** (`handle_unknown='ignore'`).
   - **`age`**: Scaled using **`StandardScaler`**.
2. **Classifier:**
   - **`LogisticRegression`** (`max_iter=1000`, `random_state=42`).

### Model Evaluation
Evaluated on an 80/20 stratified hold-out test set (180 samples) with an **Overall Accuracy of `85.56%`**:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Female (0)** | 0.87 | 0.83 | 0.85 | 90 |
| **Male (1)** | 0.84 | 0.88 | 0.86 | 90 |
| **Macro / Weighted Avg** | **0.86** | **0.86** | **0.86** | **180** |

### Imputation Results & Key Artifacts
After predicting labels for the 440 missing records (`gender == 'none'`), the dataset has **0 remaining missing values** (**Final Female Count:** 678, **Final Male Count:** 662).
- `gender_classification.ipynb`: Complete notebook covering EDA, preprocessing, model evaluation, and imputation.
- `users_cleaned.csv`: Output dataset with 100% of missing gender values resolved.
- `gender_predictor.joblib`: Exported `Pipeline` artifact containing the fitted preprocessor and classifier.
