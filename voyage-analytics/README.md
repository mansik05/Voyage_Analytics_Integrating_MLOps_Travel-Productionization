# Voyage Analytics - Dockerized architecture

    Streamlit app (port 8501)
        |-- Flight page  --HTTP-->  flight-api (Flask + gunicorn, port 5001)
        |-- Hotel page   --> recommendation logic + similarity matrix (inside the app)
        |-- Gender page  --> saved model gender_predictor.joblib (inside the app)

## Run everything

    docker compose up --build

Then open http://localhost:8501 (app) and http://localhost:5001/health (API).
Stop with `docker compose down`.

## Layout
- flight_api/      Flask API, trained flight model + preprocessor, Dockerfile
- streamlit_app/   Home.py + pages/ (flight, hotel, gender), models, data, Dockerfile
- k8s/            Kubernetes manifests for the flight API (see K8S.md)
- scripts/build_assets.py   rebuilds hotel and gender assets from source_data/
- source_data/     hotels.csv, users.csv (flights.csv left out: large; only needed to rebuild routes.csv)

## Notes
- The app finds the API through FLIGHT_API_URL (set in docker-compose.yml).
- Flight price is in dataset price units. Hotel prices are also dataset units (not converted).
- Gender model is for data imputation only (hold-out accuracy 85.6%).
