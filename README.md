# 🏠 House Price Prediction System

A complete **Machine Learning** project that predicts house prices based on features such as number of rooms, house area, and location factor. Built with Python, Scikit-learn, and Flask, this project covers the full ML pipeline — from data preprocessing to model deployment via a REST API.

---

## 📋 Project Description

This project demonstrates an end-to-end machine learning workflow:

1. **Data Loading & Cleaning** — Loads a housing CSV dataset and handles missing values, duplicates, and data validation.
2. **Exploratory Data Analysis** — Generates insightful visualizations including price distributions, correlation heatmaps, and scatter plots.
3. **Model Training** — Trains a Linear Regression model using Scikit-learn with feature scaling via StandardScaler.
4. **Model Evaluation** — Evaluates performance using Mean Squared Error (MSE) and R² Score metrics.
5. **REST API Deployment** — Serves predictions through a Flask API, accepting JSON input and returning predicted prices.

---

## ✨ Features

- ✅ **Data Preprocessing** — Automated cleaning, missing value handling, and duplicate removal
- ✅ **Feature Selection** — Identifies key predictive features (rooms, area, location factor)
- ✅ **Linear Regression Model** — Trained with StandardScaler normalization for optimal performance
- ✅ **Model Evaluation** — MSE and R² Score metrics with performance interpretation
- ✅ **Data Visualizations** — Price distribution, correlation heatmap, and prediction vs actual plots
- ✅ **Flask REST API** — Simple API endpoint for real-time predictions
- ✅ **Input Validation** — Robust error handling and input validation on API endpoints
- ✅ **Jupyter Notebook** — Interactive analysis notebook for exploration and experimentation

---

## 🛠️ Tech Stack

| Technology    | Purpose                          |
|---------------|----------------------------------|
| **Python**    | Programming Language             |
| **Pandas**    | Data Manipulation & Analysis     |
| **NumPy**     | Numerical Computations           |
| **Scikit-learn** | Machine Learning Model        |
| **Matplotlib** | Data Visualization              |
| **Seaborn**   | Statistical Visualizations       |
| **Flask**     | REST API Framework               |
| **Joblib**    | Model Serialization              |

---

## 📁 Project Structure

```
house-price-prediction-ml/
│
├── dataset/
│   └── housing.csv              # Housing dataset (100 records, 7 features)
│
├── model/
│   ├── train_model.py           # Model training pipeline script
│   ├── house_price_model.pkl    # Trained model (generated after training)
│   └── scaler.pkl               # Feature scaler (generated after training)
│
├── app/
│   └── app.py                   # Flask REST API application
│
├── notebooks/
│   └── analysis.ipynb           # Jupyter notebook for EDA
│
├── screenshots/
│   ├── data_analysis.png        # Price distribution visualization
│   ├── model_training.png       # Feature correlation heatmap
│   └── prediction_output.png    # Predicted vs actual prices plot
│
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore rules
```

---

## 📸 Screenshots

### 📊 Price Distribution Analysis
![Price Distribution](screenshots/data_analysis.png)

### 🔥 Feature Correlation Heatmap
![Correlation Heatmap](screenshots/model_training.png)

### 🎯 Prediction vs Actual Prices
![Prediction Output](screenshots/prediction_output.png)

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.8+** installed on your system
- **pip** (Python package manager)

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/house-price-prediction-ml.git
cd house-price-prediction-ml
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### 1️⃣ Train the Model

Run the training script to preprocess data, train the model, and generate visualizations:

```bash
python model/train_model.py
```

**Expected Output:**
```
============================================================
  HOUSE PRICE PREDICTION - MODEL TRAINING
============================================================

📂 Loading dataset from: dataset/housing.csv
✅ Dataset loaded successfully! Shape: (100, 7)

──────────────────────────────────────────────────────────────
  DATA CLEANING & PREPROCESSING
──────────────────────────────────────────────────────────────

✅ No missing values found!
✅ No duplicate rows found!

──────────────────────────────────────────────────────────────
  MODEL TRAINING
──────────────────────────────────────────────────────────────

🤖 Model: Linear Regression
✅ Model trained successfully!

──────────────────────────────────────────────────────────────
  MODEL EVALUATION
──────────────────────────────────────────────────────────────

📏 Mean Squared Error (MSE):   ...
📏 R² Score:                   ...

============================================================
  TRAINING COMPLETE ✅
============================================================
```

This will also:
- Save the trained model to `model/house_price_model.pkl`
- Save the scaler to `model/scaler.pkl`
- Generate visualization plots in the `screenshots/` folder

### 2️⃣ Run the Flask API

After training the model, start the Flask API:

```bash
python app/app.py
```

The API will start on `http://127.0.0.1:5000`

### 3️⃣ Test Predictions

#### Using `curl`:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"rooms": 4, "area": 2000, "location_factor": 8}'
```

#### Using Python `requests`:

```python
import requests

url = "http://127.0.0.1:5000/predict"
data = {
    "rooms": 4,
    "area": 2000,
    "location_factor": 8
}

response = requests.post(url, json=data)
print(response.json())
```

#### Using Postman:

1. Set the method to **POST**
2. Enter URL: `http://127.0.0.1:5000/predict`
3. Go to **Body** → **raw** → **JSON**
4. Enter the request body (see example below)
5. Click **Send**

---

## 📡 API Endpoints

| Method | Endpoint    | Description                  |
|--------|-------------|------------------------------|
| GET    | `/`         | Welcome message & API info   |
| POST   | `/predict`  | Predict house price          |
| GET    | `/health`   | API health check             |

---

## 📨 Example API Request & Response

### Request

```http
POST /predict HTTP/1.1
Host: 127.0.0.1:5000
Content-Type: application/json

{
    "rooms": 4,
    "area": 2000,
    "location_factor": 8
}
```

### Response (Success)

```json
{
    "status": "success",
    "predicted_price": 348250.75,
    "formatted_price": "₹10,447,522.50",
    "input_features": {
        "rooms": 4.0,
        "area": 2000.0,
        "location_factor": 8.0
    },
    "model": "Linear Regression"
}
```

### Response (Error — Missing Fields)

```json
{
    "status": "error",
    "message": "Missing required fields: area, location_factor",
    "required_fields": ["rooms", "area", "location_factor"],
    "example": {
        "rooms": 4,
        "area": 2000,
        "location_factor": 8
    }
}
```

---

## 📊 Model Performance

| Metric                      | Value       |
|-----------------------------|-------------|
| **Mean Squared Error (MSE)**| ~Computed   |
| **R² Score**                | ~0.99+      |

> *Exact values are computed during training. Run `python model/train_model.py` to see actual results.*

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

Built with ❤️ as a Machine Learning portfolio project.
