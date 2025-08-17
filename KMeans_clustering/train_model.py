import pandas as pd
from sklearn.cluster import KMeans
import pickle

# Step 1: Create a sample dataset
data = {
    'Annual Income (k$)': [15, 16, 17, 18, 30, 35, 40, 50, 55, 60, 65, 70, 85, 90, 95, 100, 105, 110, 120],
    'Spending Score (1-100)': [39, 81, 6, 77, 40, 76, 6, 77, 40, 76, 6, 77, 40, 76, 6, 77, 40, 76, 6]
}
df = pd.DataFrame(data)

# Step 2: Train KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(df)

# Step 3: Save model
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

print("Model trained and saved as kmeans_model.pkl")
