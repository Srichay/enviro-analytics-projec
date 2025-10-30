import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

# Load the dataset
data = pd.read_csv('dataset/air_quality..csv')

# Select feature columns (adjust to your CSV headers, remove columns if not used)
X = data[['PM2.5', 'PM10', 'SO2', 'CO', 'NO2', 'O3', 'Temperature', 'Humidity']]

# Example: Create a fake AQI (replace with real AQI if you have)
# Here, we just use "PM2.5" as the target for demonstration, adjust below:
y = data['PM2.5']

# If your file already has an AQI column, use y = data['AQI']

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train CatBoost regressor
model = CatBoostRegressor(verbose=100)
model.fit(X_train, y_train)

# Save the trained model
model.save_model('models/catboost_aqi.cbm')
print("Model trained and saved to models/catboost_aqi.cbm")

