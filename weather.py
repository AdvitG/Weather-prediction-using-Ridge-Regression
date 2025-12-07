import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df= pd.read_csv("weatherHistory.csv")
print("Shape: ",df.shape)
df.head()

df.info()
df.describe()

print(df.isnull().sum())


df['Precip Type']=df['Precip Type'].fillna('none')
df.drop_duplicates()
print("Missnig value after cleaning :",df.isnull().sum())


features=[
    'Apparent Temperature (C)',
    'Humidity',
    'Wind Speed (km/h)',
    'Wind Bearing (degrees)',
    'Visibility (km)',
    'Pressure (millibars)',
    'Precip Type'
]
X=df[features.copy()]
y=df['Temperature (C)']


print(df['Precip Type'].unique())

precip_map={'rain':1,'snow':2,'none':0}
X['Precip Type']=X['Precip Type'].map(precip_map)
print(X['Precip Type'].value_counts())


X['wind_sin'] = np.sin(np.radians(X['Wind Bearing (degrees)']))
X['wind_cos'] = np.cos(np.radians(X['Wind Bearing (degrees)']))
X = X.drop('Wind Bearing (degrees)', axis=1)

print("Final features:",X.columns)


X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
X_train_val_scaled = scaler.transform(X_train_val)


train_sizes = np.linspace(0.1, 1.0, 10)
train_mae_list = []
val_mae_list = []

print("Training with increasing data size using cross-validation...")

for frac in train_sizes:
    n = int(frac * len(X_train_scaled))
    X_part = X_train_scaled[:n]
    y_part = y_train[:n]

    model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

    scores = cross_val_score(
        model,
        X_part,
        y_part,
        cv=5,
        scoring='neg_mean_absolute_error'
    )

    val_mae = -np.mean(scores)
    val_mae_list.append(val_mae)


    model.fit(X_part, y_part)
    y_pred_train = model.predict(X_part)
    train_mae = mean_absolute_error(y_part, y_pred_train)
    train_mae_list.append(train_mae)

    print(f"Data: {frac*100:>3.0f}% | Train MAE: {train_mae:.3f} | Val MAE (CV): {val_mae:.3f}")


y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("\nSample Predictions:")
sample = pd.DataFrame({
    'Actual': y_test.values[:5].round(2),
    'Predicted': y_pred[:5].round(2)
})
sample['Error'] = (sample['Actual'] - sample['Predicted']).round(2)
print(sample)
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.3f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, label='Predicted vs Actual')
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    label='Perfect Prediction (y = x)'
)
plt.xlabel("Actual Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")
plt.title("Ridge Regression: Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.show()



