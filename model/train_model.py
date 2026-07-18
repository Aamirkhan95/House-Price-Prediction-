import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ── 1. Load the data ──────────────────────────────────────────
df = pd.read_csv("model/house_data.csv")

# ── 2. Convert yes/no columns to 1/0 ──────────────────────────
yes_no_columns = ["mainroad", "guestroom", "basement",
                   "hotwaterheating", "airconditioning", "prefarea"]

for col in yes_no_columns:
    df[col] = df[col].map({"yes": 1, "no": 0})

# ── 3. One-hot encode furnishingstatus ────────────────────────
# This turns 1 text column into multiple 0/1 columns, e.g.:
#   furnishingstatus            ->  furnishingstatus_semi-furnished | furnishingstatus_unfurnished
#   "furnished"                 ->  0                                | 0
#   "semi-furnished"            ->  1                                | 0
#   "unfurnished"                ->  0                                | 1
# (drop_first=True avoids one redundant column - "furnished" is
#  represented by both other columns being 0)
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)

# ── 4. Separate features (X) from target (y) ──────────────────
X = df.drop("price", axis=1)
y = df["price"]

# Save the exact column order/names — we'll need this later when
# a user submits a prediction form, so the input matches exactly.
feature_columns = X.columns.tolist()
print("Features the model expects:", feature_columns)

# ── 5. Train/test split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 6. Scale numeric features ──────────────────────────────────
# This puts all numbers on a similar scale (e.g. "area" in
# thousands vs "bedrooms" as single digits) so the model
# doesn't unfairly weigh large-numbered columns more.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 7. Train two models and compare ─────────────────────────────
linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)
linear_preds = linear_model.predict(X_test_scaled)

forest_model = RandomForestRegressor(n_estimators=100, random_state=42)
forest_model.fit(X_train_scaled, y_train)
forest_preds = forest_model.predict(X_test_scaled)

print("\n--- Linear Regression ---")
print("R² score:", round(r2_score(y_test, linear_preds), 3))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, linear_preds), 2))

print("\n--- Random Forest ---")
print("R² score:", round(r2_score(y_test, forest_preds), 3))
print("Mean Absolute Error:", round(mean_absolute_error(y_test, forest_preds), 2))

# ── 8. Pick the better model automatically ──────────────────────
if r2_score(y_test, forest_preds) > r2_score(y_test, linear_preds):
    best_model = forest_model
    print("\n✅ Random Forest performed better — saving that one.")
else:
    best_model = linear_model
    print("\n✅ Linear Regression performed better — saving that one.")

# ── 9. Save everything the website will need ─────────────────────
with open("model/model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("model/feature_columns.pkl", "wb") as f:
    pickle.dump(feature_columns, f)

print("\nSaved model.pkl, scaler.pkl, and feature_columns.pkl in the model/ folder.")