# Weather Temperature Prediction using Random Forest

## Overview
This project builds a machine learning pipeline to predict **Temperature (°C)** using historical weather data.  
A **Random Forest Regressor** is trained on multiple meteorological features, validated using cross-validation, and evaluated on a held-out test set.

---

## Dataset
**File:** `weatherHistory.csv`

### Target Variable
- `Temperature (C)`

### Input Features
- Apparent Temperature (C)  
- Humidity  
- Wind Speed (km/h)  
- Visibility (km)  
- Pressure (millibars)  
- Precip Type (categorical)  
- Wind Direction (encoded using sine and cosine transformation)

### Data Preparation
- Missing values in `Precip Type` are filled with `"none"`.
- Categorical precipitation type is mapped as:
  - `none → 0`
  - `rain → 1`
  - `snow → 2`
- Wind bearing is converted into cyclical features:
  - `sin(wind_angle)`
  - `cos(wind_angle)`
- Numerical features are standardized using **StandardScaler**.

---

## Model
- **Algorithm:** Random Forest Regressor
- **Number of Trees:** 200
- **Max Depth:** None
- **Validation:** 5-fold Cross-Validation
- **Metric:** Mean Absolute Error (MAE)

---

## Training Strategy
1. Dataset split:
   - 64% Training  
   - 16% Validation  
   - 20% Test  
2. Learning behavior is analyzed using incremental training sizes (10% → 100% of training data).
3. For each subset:
   - Training MAE is recorded
   - Validation MAE is computed via cross-validation

---

## Evaluation Metrics
The final model is evaluated on unseen test data using:
- Mean Absolute Error (MAE)  
- Mean Squared Error (MSE)  
- Root Mean Squared Error (RMSE)  
- R² Score  

A scatter plot compares **Actual vs Predicted Temperature**.

---

## Results
- The model demonstrates strong predictive performance with low error and high R².
- Visualization confirms a close alignment between predictions and ground truth.
- Cross-validation ensures robustness and reduces overfitting risk.

---

## Dependencies
- Python 3.x  
- NumPy  
- Pandas  
- Matplotlib  
- scikit-learn  

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## How to Run
1. Place `weatherHistory.csv` in the project directory.
2. Run the script:
```bash
python weather.py
```
3. Model training, evaluation metrics, and plots will be generated automatically.

---

## Notes
- Feature scaling is used for consistency, though not strictly required for Random Forest.
- Cyclical encoding of wind direction improves model expressiveness.
- Cross-validation is used instead of a single validation split for stable performance estimation.

---

## Contributors
Advit Garg
Akshat Sharma
Jigyasa Kapoor
Tanay Mukker
