# Heart Disease Prediction API

This project contains a machine learning pipeline for heart disease prediction and a FastAPI backend designed to serve predictions via a RESTful API.

---

## 📂 Project Structure

```text
Heart_disease/
├── heart_disease_uci.csv   # UCI Heart Disease dataset
├── heart_disease.ipynb     # Jupyter notebook containing training and analysis
├── heart_pipeline.pkl      # Serialized scikit-learn model pipeline
└── backend/
    ├── main.py             # FastAPI backend app
    └── requirements.txt    # Python package dependencies
```

---

## 🧠 Machine Learning Model

- **Model**: Logistic Regression
- **Preprocessing Pipeline**: 
  - **Numeric features** (`age`, `trestbps`, `chol`, `thalch`, `oldpeak`): Imputed with the median, then standardized via `StandardScaler`.
  - **Categorical features** (`sex`, `dataset`, `cp`, `fbs`, `restecg`, `exang`, `slope`): Imputed with the most frequent category, then encoded using `OneHotEncoder`.
- **Serialization**: Saved as `heart_pipeline.pkl` using `joblib`.

---

## ⚡ FastAPI Backend

The backend is built with **FastAPI**, **Pydantic** for validation, and **Pandas** to feed structured data to the model.

### Features
* Loads the model pipeline **once** on startup to keep inference fast.
* Validates incoming client JSON payloads automatically.
* Exposes an interactive documentation dashboard (Swagger UI).

---

## 🚀 Setup & Local Execution

### 1. Install Dependencies
Run this command to install the required Python packages:
```bash
pip install -r backend/requirements.txt
```

### 2. Run the Application
Start the Uvicorn server:

* **From the `backend/` directory:**
  ```bash
  uvicorn main:app --reload
  ```
* **From the root directory (`Heart_disease/`):**
  ```bash
  uvicorn backend.main:app --reload
  ```

---

## 🔌 API Endpoints

### 1. Home / Health Check
* **Method**: `GET`
* **Path**: `/`
* **Response**:
  ```json
  {"message": "Heart Disease API Running"}
  ```

### 2. Predict Heart Disease
* **Method**: `POST`
* **Path**: `/predict`
* **Request Body (JSON)**:
  ```json
  {
    "age": 63.0,
    "sex": "Male",
    "dataset": "Cleveland",
    "cp": "typical angina",
    "trestbps": 145.0,
    "chol": 233.0,
    "fbs": true,
    "restecg": "lv hypertrophy",
    "thalch": 150.0,
    "exang": false,
    "oldpeak": 2.3,
    "slope": "downsloping"
  }
  ```
* **Response**:
  ```json
  {
    "prediction": 1,
    "probability": 0.62937598,
    "status": "success"
  }
  ```

---

## 🧪 Testing the API

### Interactive Docs (Swagger UI)
While the server is running, navigate to:
👉 **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**  
Here you can interactively send requests to `/predict` directly from your browser.

### Using `curl`
Execute this in your terminal:
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
    "age": 63.0,
    "sex": "Male",
    "dataset": "Cleveland",
    "cp": "typical angina",
    "trestbps": 145.0,
    "chol": 233.0,
    "fbs": true,
    "restecg": "lv hypertrophy",
    "thalch": 150.0,
    "exang": false,
    "oldpeak": 2.3,
    "slope": "downsloping"
  }'
```
