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

# ── Load trained model, scaler, and feature list ONCE at startup ──
with open("model/model.pkl", "rb") as f:
    house_model = pickle.load(f)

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


# ── PREDICT ROUTE ─────────────────────────────────────────────
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    if request.method == "POST":
        # ── 1. Read raw form values ──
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

        furnishingstatus = request.form.get("furnishingstatus")  # "furnished" / "semi-furnished" / "unfurnished"
        furnishingstatus_semi = 1 if furnishingstatus == "semi-furnished" else 0
        furnishingstatus_unfurnished = 1 if furnishingstatus == "unfurnished" else 0

        # ── 2. Build input row in the EXACT order the model expects ──
        input_dict = {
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
            "furnishingstatus_semi-furnished": furnishingstatus_semi,
            "furnishingstatus_unfurnished": furnishingstatus_unfurnished,
        }

        input_row = [input_dict[col] for col in feature_columns]
        input_array = np.array(input_row).reshape(1, -1)

        # ── 3. Scale it the same way training data was scaled ──
        input_scaled = house_scaler.transform(input_array)

        # ── 4. Predict ──
        predicted_price = house_model.predict(input_scaled)[0]
        predicted_price = round(predicted_price, 2)

        return render_template("result.html", price=predicted_price)

    return render_template("predict.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)