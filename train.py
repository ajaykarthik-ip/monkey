import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset
df = pd.read_csv("monkey_heart_rate_dataset.csv")

print("Dataset loaded ✅")
print(df.head())

# 2. Features & Target
features = [
    "Red_Intensity",
    "Green_Intensity",
    "Blue_Intensity",
    "iPPG_Signal",
    "PulseRate_iPPG(BPM)",
    "PulseRate_Ref(BPM)"
]
X = df[features]
y = df["Activity_Level"]

# 3. Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# 5. Model Training (Random Forest)
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# 6. Predictions
y_pred = model.predict(X_test)

# 7. Evaluation
print("\n✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# 8. Save Model
import joblib
joblib.dump(model, "monkey_activity_model.pkl")
joblib.dump(label_encoder, "activity_label_encoder.pkl")
print("\nModel saved as monkey_activity_model.pkl")
