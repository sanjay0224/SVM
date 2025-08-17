# train_model.py
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import joblib

# Simple dataset (Height in cm, Weight in kg)
data = {
    "Height": [170, 165, 180, 175, 160, 155, 185, 172],
    "Weight": [70, 55, 80, 75, 50, 45, 90, 68],
    "Gender": ["Male", "Female", "Male", "Male", "Female", "Female", "Male", "Male"]
}

df = pd.DataFrame(data)

# Encode labels
label_encoder = LabelEncoder()
df["Gender"] = label_encoder.fit_transform(df["Gender"])  # Male=1, Female=0

# Features & labels
X = df[["Height", "Weight"]]
y = df["Gender"]

# Train SVM model
clf = SVC(kernel='linear')
clf.fit(X, y)

# Save model
joblib.dump({
    "model": clf,
    "label_encoder": label_encoder
}, "model.pkl")

print("✅ Model trained and saved as model.pkl")
