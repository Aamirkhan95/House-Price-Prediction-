from flask import Flask, render_template, request, session, redirect, url_for
from datetime import date
import pickle
import numpy as np

app = Flask(__name__)
app.secret_key = "change_this_later_to_something_random"

# ── Temporary in-memory user store ──────────────────────────
# (No real database yet. Every signup gets added here.
#  Restarting the server wipes it, except the admin account below.)
USERS = {
    "admin": {
        "password": "test1234",
        "full_name": "Admin User",
    }
}
# ── Load ALL trained models, scaler, and feature list ONCE at startup ──
with open("model/all_models.pkl", "rb") as f:
    all_models = pickle.load(f)

with open("model/scaler.pkl", "rb") as f:
    house_scaler = pickle.load(f)

with open("model/feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)
# ── LOGIN ROUTE ──────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if username in USERS and USERS[username]["password"] == password:
            session["logged_in"] = True
            session["username"] = username
            return redirect(url_for("home"))

        return render_template("login.html", error="Invalid username or password!")

    return render_template("login.html")


# ── SIGNUP ROUTE ─────────────────────────────────────────────
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        full_name = request.form.get("full_name", "").strip()

        form_data = {"username": username, "full_name": full_name}

        # ── Validations ──
        if not username or len(username) < 4:
            return render_template("signup.html", error="Username must be at least 4 characters.", form_data=form_data)

        if username in USERS:
            return render_template("signup.html", error=f"Username '{username}' already exists!", form_data=form_data)

        if len(password) < 8:
            return render_template("signup.html", error="Password must be at least 8 characters.", form_data=form_data)

        if password != confirm_password:
            return render_template("signup.html", error="Passwords do not match!", form_data=form_data)

        if not full_name:
            return render_template("signup.html", error="Full name is required.", form_data=form_data)

        # ── Save new user ──
        USERS[username] = {
            "password": password,
            "full_name": full_name,
        }

        return redirect(url_for("login"))

    return render_template("signup.html")


# ── HOME ROUTE ───────────────────────────────────────────────
@app.route("/")
def home():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    return render_template("home.html", username=session.get("username"))


# ── LOGOUT ─────────────────────────────────────────────────────
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── PREDICT ROUTE (runs ALL models at once) ───────────────────────
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    if request.method == "POST":
        area = float(request.form.get("area"))
        bedrooms = int(request.form.get("bedrooms"))
        bathrooms = int(request.form.get("bathrooms"))
        stories = int(request.form.get("stories"))
        parking = int(request.form.get("parking"))

        mainroad = 1 if request.form.get("mainroad") == "yes" else 0
        guestroom = 1 if request.form.get("guestroom") == "yes" else 0
        basement = 1 if request.form.get("basement") == "yes" else 0
        hotwaterheating = 1 if request.form.get("hotwaterheating") == "yes" else 0
        airconditioning = 1 if request.form.get("airconditioning") == "yes" else 0
        prefarea = 1 if request.form.get("prefarea") == "yes" else 0

        furnishingstatus = request.form.get("furnishingstatus")
        locality = request.form.get("locality")

        # ── Base (non-category) values, matched by exact column name ──
        base_values = {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "parking": parking,
            "prefarea": prefarea,
        }

        input_row = []
        for col in feature_columns:
            if col in base_values:
                input_row.append(base_values[col])
            elif col.startswith("furnishingstatus_"):
                category = col.replace("furnishingstatus_", "")
                input_row.append(1 if furnishingstatus == category else 0)
            elif col.startswith("locality_"):
                category = col.replace("locality_", "")
                input_row.append(1 if locality == category else 0)
            else:
                input_row.append(0)  # safety fallback, shouldn't normally trigger

        input_array_raw = np.array(input_row).reshape(1, -1)
        input_array_scaled = house_scaler.transform(input_array_raw)
        # ── Run the SAME input through every model, collect results ──
        results = []
        for key, info in all_models.items():
            input_final = input_array_scaled if info["needs_scale"] else input_array_raw
            prediction = info["model"].predict(input_final)[0]

            results.append({
                "key": key,
                "name": info["name"],
                "icon": info["icon"],
                "color": info["color"],
                "price": round(prediction, 2),
                "r2_score": info["r2_score"],
                "mae": info["mae"],
            })

        # ── Sort so the most reliable model (highest R²) shows first ──
        results.sort(key=lambda r: r["r2_score"], reverse=True)

        return render_template("result.html", results=results)

    return render_template("predict.html")

if __name__ == "__main__":
    app.run(debug=True, port=5000)