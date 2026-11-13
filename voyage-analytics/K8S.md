# Kubernetes deployment (flight price API)

Matches the architecture diagram: Flask API -> Docker container -> Kubernetes -> running service.

    Streamlit app  --HTTP-->  Service flight-api (NodePort 30500)  -->  2 pods (Flask + gunicorn)

## One-time setup (Docker Desktop)
1. Docker Desktop -> Settings -> Kubernetes -> tick "Enable Kubernetes" (choose "kubeadm"), Apply & restart.
2. Wait until the Kubernetes status (bottom-left) is green.
3. The image must exist locally (it does after `docker compose build`):
       docker images        # expect voyage-flight-api:1.0

## Deploy
    kubectl config use-context docker-desktop
    kubectl apply -f k8s/
    kubectl get pods -n voyage -w          # wait for both pods 1/1 Running (Ctrl+C to exit)

## Test the API running in Kubernetes
    curl http://localhost:30500/health
Postman: POST http://localhost:30500/predict with the same JSON body as before
(use city names like "Recife (PE)").
If localhost:30500 does not respond:
    kubectl port-forward -n voyage svc/flight-api 5001:5001
and use http://localhost:5001 instead.

## Use it from the Streamlit app
Stop the earlier compose stack first (`docker compose down`), then:
    docker compose -f docker-compose.k8s.yml up --build
Open http://localhost:8501 - the Flight page now gets its prices from the Kubernetes pods.
(If you used the port-forward above, set FLIGHT_API_URL to http://host.docker.internal:5001.)

## Show Kubernetes doing its job
    kubectl get pods -n voyage                                         # 2 replicas
    kubectl scale deployment flight-api -n voyage --replicas=3         # scale up
    kubectl delete pod -n voyage -l app=flight-api --wait=false        # a pod is killed...
    kubectl get pods -n voyage                                         # ...and recreated automatically

## Debug
    kubectl get all -n voyage
    kubectl logs -n voyage deploy/flight-api
    kubectl describe pod -n voyage -l app=flight-api

## Remove
    kubectl delete -f k8s/
