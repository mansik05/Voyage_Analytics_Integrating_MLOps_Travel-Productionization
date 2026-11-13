
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install project dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy flight application
COPY flight/ ./flight/

# Copy trained model
COPY models/ ./models/

# Copy preprocessing artifact
COPY data/processed/preprocessor.pkl ./data/processed/preprocessor.pkl

EXPOSE 5001

CMD ["python", "flight/app.py"]
