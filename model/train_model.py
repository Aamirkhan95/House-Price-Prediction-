import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# ── 1. Load the data ──────────────────────────────────────────
df = pd.read_csv("model/house_data_chennai.csv")

# ── 2. Convert yes/no columns to 1/0 ──────────────────────────
yes_no_columns = ["mainroad", "guestroom", "basement",
                   "hotwaterheating", "airconditioning", "prefarea"]

for col in yes_no_columns:
    df[col] = df[col].map({"yes": 1, "no": 0})

# ── 3. One-hot encode furnishingstatus ────────────────────────
df = pd.get_dummies(df, columns=["furnishingstatus", "locality"], drop_first=True)

# ── 4. Separate features (X) from target (y) ──────────────────
X = df.drop("price", axis=1)
y = df["price"]

feature_columns = X.columns.tolist()
print("Features the models expect:", feature_columns)

# ── 5. Train/test split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 6. Scale numeric features ──────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 7. Define all models ────────────────────────────────────────
# Same idea as the reference project: several algorithms, each
# with its own metadata (name, icon, description, whether it
# needs scaled input), all trained and compared side by side.
models = {
    "linear_regression": {
        "model": LinearRegression(),
        "name": "Linear Regression",
        "description": "Fits a straight-line relationship between features and price. Fast & easy to interpret.",
        "icon": "📈",
        "color": "#0d6efd",
        "needs_scale": True,
    },
    "random_forest": {
        "model": RandomForestRegressor(n_estimators=100, random_state=42),
        "name": "Random Forest",
        "description": "Combines 100 decision trees. Usually robust and accurate on varied data.",
        "icon": "🌳",
        "color": "#198754",
        "needs_scale": False,
    },
    "decision_tree": {
        "model": DecisionTreeRegressor(max_depth=6, random_state=42),
        "name": "Decision Tree",
        "description": "A single set of if-else rules splitting on features. Easy to visualize.",
        "icon": "🌿",
        "color": "#fd7e14",
        "needs_scale": False,
    },
    "knn": {
        "model": KNeighborsRegressor(n_neighbors=5),
        "name": "K-Nearest Neighbors",
        "description": "Predicts price based on the 5 most similar houses in the training data.",
        "icon": "🔵",
        "color": "#6f42c1",
        "needs_scale": True,
    },
    "svr": {
        "model": SVR(kernel="rbf"),
        "name": "Support Vector Regression",
        "description": "Finds a flexible curve through the data. Good for complex, non-linear patterns.",
        "icon": "⚡",
        "color": "#dc3545",
        "needs_scale": True,
    },
}

# ── 8. Train & evaluate each model ──────────────────────────────
trained = {}
print("\nTraining all models...\n")
for key, info in models.items():
    m = info["model"]
    X_tr = X_train_scaled if info["needs_scale"] else X_train
    X_te = X_test_scaled if info["needs_scale"] else X_test

    m.fit(X_tr, y_train)
    preds = m.predict(X_te)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    trained[key] = {
        "model": m,
        "name": info["name"],
        "description": info["description"],
        "icon": info["icon"],
        "color": info["color"],
        "needs_scale": info["needs_scale"],
        "r2_score": round(r2, 3),
        "mae": round(mae, 2),
    }
    print(f"  {info['icon']} {info['name']:<28} R²: {r2:.3f}   MAE: {mae:,.2f}")

# ── 9. Save everything the website needs ─────────────────────────
with open("model/all_models.pkl", "wb") as f:
    pickle.dump(trained, f)

with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("model/feature_columns.pkl", "wb") as f:
    pickle.dump(feature_columns, f)

print("\n✅ Saved all_models.pkl, scaler.pkl, feature_columns.pkl in model/")