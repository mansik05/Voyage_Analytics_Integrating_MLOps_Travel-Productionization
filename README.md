# Project Modules

## 1. Flight Price Prediction

### Overview

The Flight Price Prediction module uses regression algorithms to estimate flight ticket prices based on flight-related attributes such as origin, destination, flight type, travel time, distance, airline agency and travel date.

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Random Forest
- Flask
- MLflow
- Docker
- Kubernetes
- Postman

### Machine Learning Workflow

1. Dataset inspection and validation.
2. Data cleaning and preprocessing.
3. Feature engineering and encoding.
4. Training and evaluation of regression models.
5. Model comparison using MAE, RMSE and R².
6. Selection of the best-performing model.
7. MLflow experiment tracking and model registration.

### Models Implemented

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

**Selected Model:** Random Forest Regressor

### Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### MLflow Integration

MLflow is used for:

- Experiment tracking.
- Logging model parameters and evaluation metrics.
- Logging trained model artifacts.
- Model registration and version management.

Registered model name: `FlightPricePredictionModel`

### Flask REST API

A Flask REST API exposes the trained model for flight price predictions.

**Available Endpoints**

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Predict flight ticket price |

**Sample Prediction Request**

```json
{
    "from": "Recife",
    "to": "Florianopolis",
    "flightType": "economic",
    "time": 1.5,
    "distance": 500,
    "agency": "Rainbow",
    "date": "2022-06-15"
}
```

**Sample API Response**

```json
{
    "currency": "dataset price units",
    "predicted_price": 709.36,
    "status": "success"
}
```

*The predicted price shown above is an example from API testing.*

### Running the Flask API

From the project root:

```bash
python flight/app.py
```

The API runs locally at:

`http://127.0.0.1:5001`

### API Testing

The Flask REST API has been tested using Postman.

- Health check endpoint tested successfully.
- Flight price prediction endpoint tested successfully.
- JSON prediction response received with HTTP 200.

### Docker and Kubernetes Deployment

The Flight Price Prediction model was containerized using Docker to ensure portability and consistent execution across environments.

**Docker Implementation:**

- Created a Dockerfile to package the Flask REST API and trained machine learning model.
- Included the trained Random Forest model and preprocessing artifact in the Docker image.
- Configured the Flask application to listen on `0.0.0.0` for external container access.
- Built the Docker image and executed the application inside a Docker container.
- Tested the prediction API successfully using Postman.

**Docker Image:** `flight-price-api:1.0`

**Build Docker Image**

Run from the project root:

```bash
docker build -f flight/Dockerfile -t flight-price-api:1.0 .
```

**Run Docker Container**

```bash
docker run -d --name flight-price-api -p 5001:5001 flight-price-api:1.0
```

**Verify Running Container**

```bash
docker ps
```

The Flask API is accessible at:

`http://localhost:5001`

### Kubernetes Deployment

The containerized Flight Price Prediction API was deployed using Kubernetes through Docker Desktop.

**Prerequisites:**
- Docker Desktop installed and running.
- Kubernetes enabled in Docker Desktop.
- kubectl installed and configured to use the docker-desktop context.
- Flight Price Prediction Docker image built locally.

**Kubernetes Implementation:**

- Created a Kubernetes Deployment configuration.
- Deployed the existing Docker image `flight-price-api:1.0`.
- Configured two initial replicas of the Flask API.
- Created a Kubernetes NodePort Service to expose the application.
- Tested the prediction endpoint through the Kubernetes Service.
- Successfully scaled the deployment from two to four replicas.

**Kubernetes Configuration Files:**

- `flight/deployment.yaml` – Defines the application deployment and replica configuration.
- `flight/service.yaml` – Exposes the application through a NodePort Service.

**Deploy Application**

```bash
kubectl apply -f flight/deployment.yaml
```

**Create Kubernetes Service**

```bash
kubectl apply -f flight/service.yaml
```

**Verify Pods**

```bash
kubectl get pods
```

**Verify Deployment**

```bash
kubectl get deployments
```

**Verify Service**

```bash
kubectl get services
```

**Access Prediction API Through Kubernetes**

**Method:** POST

**URL:** `http://localhost:30001/predict`

**Kubernetes Scaling**

The deployment was initially configured with two replicas and successfully scaled to four replicas.

```bash
kubectl scale deployment flight-price-deployment --replicas=4
```

Verify the updated replica count:

```bash
kubectl get deployments
```

**Final Deployment Status:** Successfully containerized using Docker and deployed using Kubernetes, with four running replicas and a working prediction API.

---

## 2. Gender Classification

### Overview
The Gender Classification module uses classification algorithms to predict user gender based on attributes such as company, age, and travel-related features, serving predictions through a containerized REST API. main

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
Gender_Classification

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
=======
- Flask / FastAPI
- MLflow
- Docker

### Machine Learning Workflow
1. Dataset inspection and validation.
2. Data cleaning and handling missing values.
3. Feature engineering and categorical encoding.
4. Training and evaluation of classification models.
5. Model comparison using Accuracy, Precision, Recall, and F1-Score.
6. Saving the best model pipeline using Joblib (`gender_predictor.joblib`).
7. Model tracking and deployment via REST API.

### Models Implemented
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

**Selected Model:** Logistic Regression *(or update with whichever model performed best in your notebook)*

### Model Evaluation
The models are evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
---
## 3. Hotel Recommendation System

### Overview

The Hotel Recommendation System is one of the major modules of the Voyage AI project. The objective of this module is to help users identify suitable hotels based on their travel destination, duration of stay, and budget.

The system uses a hybrid recommendation approach that combines rule-based filtering and content-based similarity techniques. Users can select their preferred destination, number of days, maximum budget, and a reference hotel. Based on these inputs, the system filters the available hotel records and recommends similar hotels that match the user's requirements.

The main purpose is to simplify hotel selection by providing relevant recommendations through an interactive application rather than requiring users to manually compare multiple hotel options.

### Technologies Used

The following technologies and libraries were used for developing the Hotel Recommendation System:

Python: Used as the primary programming language for data preprocessing, feature engineering, and recommendation logic.

Pandas: Used for loading, cleaning, manipulating, and analysing the hotel dataset.

NumPy: Used for numerical operations and handling feature arrays and similarity matrices.

Scikit-learn: Used for TF-IDF vectorization, StandardScaler, and cosine similarity calculations.

Joblib: Used to save and load the fitted preprocessing objects and model-related assets.

Streamlit: Used to develop the interactive web application and display hotel recommendations.

VS Code: Used as the development environment for implementing and testing the application.

### Dataset

he Hotel Recommendation System uses a structured hotel dataset containing 36 records and 7 columns.

The dataset includes information about hotel names, destinations, duration, and pricing details. The important attributes used in the recommendation process are:

Attribute

Description

name

Name of the hotel

place

Destination or location of the hotel

days

Duration of the hotel package or stay

price

Hotel price

total

Total package cost

The dataset provides the information required to filter hotels according to user preferences and calculate similarity between hotel records.

### Data Preprocessing

Data preprocessing was performed to make the dataset suitable for feature transformation and similarity-based recommendations.

The following preprocessing steps were carried out:

Data Loading: The hotel dataset was loaded using Pandas.

Data Cleaning: Text fields such as hotel names and destinations were cleaned by removing unnecessary spaces.

Data Type Conversion: Numerical columns such as days, price, and total cost were converted into appropriate numeric formats.

Index Resetting: The dataset index was reset to maintain consistent row positions and alignment with the similarity matrix.

Categorical Feature Transformation: TF-IDF (Term Frequency–Inverse Document Frequency) was applied to selected text attributes, including hotel names and destinations, to convert textual information into numerical representations.

Numerical Feature Scaling: StandardScaler was used to standardize numerical features so that attributes with different value ranges could be processed on a comparable scale.

Feature Combination: The transformed categorical and numerical features were combined into a single feature representation.

After preprocessing and feature transformation, the combined feature matrix contained 32 features.

### Recommendation Approach / Algorithms

A hybrid recommendation approach was implemented by combining rule-based filtering and content-based similarity.

The recommendation process consists of the following steps:

1. Rule-Based Filtering

Initially, hotels are filtered based on the user's selected destination, duration of stay, and maximum budget. This ensures that only relevant hotel records are considered for recommendations.

2. Reference Hotel Selection

After filtering, the user selects a reference hotel. This hotel is used as the basis for finding other similar hotel options.

3. Cosine Similarity

Cosine similarity is used to measure the similarity between the selected reference hotel and other hotel records using their combined feature representations.

The formula is:

Cosine Similarity = (A · B) / (||A|| × ||B||)

Where A and B represent the feature vectors of two hotel records.

A similarity matrix of dimensions 36 × 36 was generated to store the similarity scores between all hotel records.

### Model Development and Evaluation

The eligible hotel candidates are ranked using two criteria:

The difference between the recommended hotel's duration and the user's selected duration.

The cosine similarity score, used as a secondary ranking criterion.

Hotels with a duration closer to the user's requirement receive priority. Cosine similarity is then used to rank candidates with comparable duration differences.

The system displays up to five hotel recommendations, excluding the selected reference hotel.
Model Development and Evaluation

The recommendation system was developed using content-based feature representation and a hybrid filtering approach.

The development process involved:

Loading and preprocessing the hotel dataset.

Applying TF-IDF vectorization to categorical text features.

Applying StandardScaler to numerical features.

Combining the transformed features into a unified feature matrix.

Calculating cosine similarity between hotel records.

Generating and saving the similarity matrix.

Saving the processed dataset and preprocessing assets for reuse in the Streamlit application.

Implementing filtering and ranking logic to generate recommendations based on user inputs.

The following model-related assets were saved:

hotel_data.pkl – Processed hotel dataset.

tfidf_vectorizer.pkl – Fitted TF-IDF vectorizer.

scaler.pkl – Fitted StandardScaler.

combined_features.pkl – Combined feature representations.

feature_metadata.pkl – Feature-related metadata.

similarity_matrix.npy – Precomputed cosine similarity matrix.

Evaluation:

The system was evaluated functionally by checking whether the recommendations matched the selected destination, duration, and budget.

Different search inputs were tested to verify filtering, reference hotel selection, similarity-based ranking, and recommendation display. Additional checks were performed to ensure that the dataset records remained aligned with the similarity matrix.

Since this is a small content-based recommendation dataset, conventional classification metrics such as accuracy, precision, recall, and F1-score are not applicable to the current implementation. A user-preference-based evaluation dataset would be required for a more formal recommendation-quality evaluation.

### Results

The Hotel Recommendation System successfully processes the available hotel dataset and generates recommendations based on user-selected travel preferences.

The implementation produced the following results:

Processed hotel dataset containing 36 records.

Combined feature matrix containing 32 features.

Generated cosine similarity matrix with dimensions 36 × 36.

Successfully filtered hotel records based on destination, duration, and budget.

Generated up to five ranked hotel recommendations.

Displayed hotel details, including name, destination, duration, hotel price, total package cost, and cosine similarity score.

The results demonstrate that the hybrid recommendation approach can narrow down hotel choices and provide relevant alternatives based on the available dataset.

### Application / User Interface

The Hotel Recommendation System was implemented as an interactive web application using Streamlit and developed in Visual Studio Code.

The application provides a simple interface through which users can explore hotel information and receive recommendations.

The main application components include:

1. Welcome Section

Displays the Voyage AI application title, introduction, and purpose of the platform.

2. Dashboard Overview

Displays summary information such as the total number of hotel records, number of destinations, and average package cost.

3. Dataset Preview

Provides an expandable section to view the available hotel dataset and destination-wise information.

4. Hotel Search Section

Allows users to enter their preferred destination, duration of stay, and maximum budget.

5. Reference Hotel Selection

Displays eligible hotels from which users can select a reference hotel for generating recommendations.

6. Recommendation Results

Displays the recommended hotels in individual cards containing:

Hotel name and destination.

Duration of stay.

Hotel price and total package cost.

Cosine similarity score.

Difference in duration compared with the selected requirement.

The application also provides appropriate warning messages when no suitable hotel recommendations are available.

### Deployment

[Team member to complete.]

---

# Project Structure

```text
Voyage_Analytics_Integrating_MLOps Travel Productionization/
│
├── data/
│   ├── flights.csv
│   └── processed/
│
├── flight/
│   ├── app.py
│   ├── train_model.py
│   ├── prepare_flights.py
│   ├── inspect_flights.py
│   ├── validate_flights.py
│   ├── check_data_leakage.py
│   ├── investigate_travel_pairs.py
│   ├── Dockerfile
│   ├── deployment.yaml
│   └── service.yaml
│
├── models/
│   └── flight_price_model.pkl
│
├── gender_classification/
│   └── [To be added by team member]
│
├── hotel_recommendation/
│   └── [To be added by team member]
│
├── requirements.txt
├── .gitignore
├── .dockerignore
└── README.md
```
---

# Installation and Setup

### 1. Clone the Repository

```bash
git clone <https://github.com/mansik05/Voyage_Analytics_Integrating_MLOps_Travel-Productionization>
```

### 2. Navigate to the Project Folder

```bash
cd "Voyage_Analytics_Integrating_MLOps_Travel Productionization"
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Flight Price Prediction API

```bash
python flight/app.py
```

---

# MLOps and Deployment

The project incorporates MLOps practices to manage machine learning workflows, experiment tracking, model versioning, containerization, and deployment.

The implemented workflow includes:

1. Model development and training.
2. Experiment tracking using MLflow.
3. Model registration and versioning.
4. REST API development using Flask.
5. Containerization using Docker.
6. Application deployment using Kubernetes.
7. Kubernetes Service configuration for API access.
8. Replica scaling to demonstrate application scalability.

---

# Team Contributions

| Team Member | Module | Responsibilities |
|---|---|---|
| Team Member 1 | Flight Price Prediction | Data preprocessing, regression modelling, MLflow, Flask API and deployment |
| Team Member 2 | Gender Classification | To be updated |
| Team Member 3 | Hotel Recommendation System | To be updated |
| Team Member 4 | Project coordination / integration | To be updated |

---

# Future Work

- Integrate all three project modules.
- Complete project-wide integration testing.
- Improve deployment monitoring and resource management.
- Complete project documentation and final demonstration.

---

# Acknowledgements

This project is developed collaboratively as part of the Voyage Analytics: Integrating MLOps in Travel project.
main
