# Voyage Analytics: Integrating MLOps Travel Productionization

## Project Overview

Voyage Analytics is a collaborative machine learning project focused on developing travel-related analytical solutions while integrating MLOps practices.

The project consists of three independent modules:

1. **Flight Price Prediction** – Predicting flight ticket prices using machine learning and deploying the model through a REST API.
2. **Gender Classification** – [To be completed by the Gender Classification team member.]
3. **Hotel Recommendation System** – [To be completed by the Hotel Recommendation team member.]

The project also focuses on model tracking, versioning, application deployment, containerization and scalability.

---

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

**Status:** In progress.

This section will be updated with:

- Docker image creation.
- Container execution and testing.
- Kubernetes deployment configuration.
- Kubernetes service configuration.
- Application scaling and replica testing.

---

## 2. Gender Classification

### Overview

[Team member to complete: Briefly describe the objective and purpose of the Gender Classification module.]

### Technologies Used

[Team member to complete.]

### Dataset

[Team member to complete.]

### Data Preprocessing

[Team member to complete.]

### Machine Learning Algorithms

[Team member to complete.]

### Model Training and Evaluation

[Team member to complete.]

### Results

[Team member to complete.]

### Application / Deployment

[Team member to complete.]

---

## 3. Hotel Recommendation System

### Overview

[Team member to complete: Briefly describe the objective and purpose of the Hotel Recommendation System.]

### Technologies Used

[Team member to complete.]

### Dataset

[Team member to complete.]

### Data Preprocessing

[Team member to complete.]

### Recommendation Approach / Algorithms

[Team member to complete.]

### Model Development and Evaluation

[Team member to complete.]

### Results

[Team member to complete.]

### Application / User Interface

[Team member to complete.]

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
│   └── Dockerfile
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

The project incorporates MLOps practices to manage machine learning workflows and deployment.

The planned deployment workflow includes:

1. Model development and training.
2. Experiment tracking using MLflow.
3. Model registration and versioning.
4. REST API development using Flask.
5. Containerization using Docker.
6. Application deployment using Kubernetes.
7. Scaling application replicas using Kubernetes.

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

- Complete Docker containerization of the Flight Price Prediction API.
- Deploy the containerized API using Kubernetes.
- Configure Kubernetes services and demonstrate application scaling.
- Integrate all three project modules.
- Complete project documentation and final demonstration.

---

# Acknowledgements

This project is developed collaboratively as part of the Voyage Analytics: Integrating MLOps in Travel project.