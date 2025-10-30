import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split

# Load the dataset
data = pd.read_csv('dataset/co2.csv')
data.columns = [c.strip() for c in data.columns] # Clean whitespace

print("Available columns:")
print(data.columns.tolist())

# Exact features and target (now matching your CSV)
features = [
    'Engine Size(L)',
    'Fuel Type',
    'Transmission',
    'Fuel Consumption City (L/100 km)',
    'Fuel Consumption Hwy (L/100 km)',
    'Fuel Consumption Comb (L/100 km)'
]
target = 'CO2 Emissions(g/km)'

# Encode categorical features to numbers
for col in ['Fuel Type', 'Transmission']:
    data[col] = data[col].astype('category').cat.codes

# Drop missing rows in features/target
df = data.dropna(subset=features + [target])
X = df[features]
y = df[target]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = CatBoostRegressor(verbose=100)
model.fit(X_train, y_train)

# Save model
model.save_model('models/catboost_vehicle.cbm')
print("Vehicle emissions model trained and saved to models/catboost_vehicle.cbm")
