import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load Data
df = pd.read_csv('creditcard.csv')

# Undersample to balance classes
fraud = df[df.Class == 1]
normal = df[df.Class == 0].sample(len(fraud), random_state=42)
balanced_df = pd.concat([fraud, normal])

X = balanced_df[['Time', 'Amount']]
y = balanced_df['Class']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# Save Assets
joblib.dump(model, 'fraud_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and Scaler saved successfully.")