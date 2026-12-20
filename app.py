from datetime import datetime
from flask import Flask, render_template, request, url_for, redirect

import requests
import uuid, joblib
import pandas as pd
from werkzeug.utils import secure_filename
from features import extract_features
import mysql.connector
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("API_KEY")

app=Flask(__name__)


bundle = joblib.load("disease_model.joblib")
model = bundle["model"]
scaler = bundle["scaler"]
columns = bundle["columns"]
uses_scaler = bundle["uses_scaler"]

os.makedirs("static/uploads", exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
ALLOWED = {"jpg", "jpeg", "png"}

# Fill from trusted sources (ICAR, agriculture university). Keys must match the labels exactly.
DISEASE_INFO = {
    "Tomato___Late_blight": {
        "cause": "...", "symptoms": "...", "treatment": "...", "prevention": "..."},
    # one entry per class
}



SCHEMES = [
    {
        "name": "PM-KISAN",
        "benefit": "Direct income support for farmer families, paid in instalments into the bank account.",
        "who": "Small and marginal farmer families (check the current eligibility rules).",
        "link": "https://pmkisan.gov.in",
    },
    {
        "name": "PM Fasal Bima Yojana (PMFBY)",
        "benefit": "Crop insurance against loss from drought, flood, pests and disease.",
        "who": "Farmers growing notified crops in notified areas.",
        "link": "https://pmfby.gov.in",
    },
    {
        "name": "Kisan Credit Card (KCC)",
        "benefit": "Short-term farm loans at concessional interest.",
        "who": "Farmers, tenant farmers and sharecroppers. Apply at your bank.",
        "link": "https://www.myscheme.gov.in",
    },
    {
        "name": "Soil Health Card",
        "benefit": "Soil test report with fertilizer recommendations for your field.",
        "who": "All farmers.",
        "link": "https://soilhealth.dac.gov.in",
    },
    {
        "name": "e-NAM",
        "benefit": "Online platform to sell produce to buyers across mandis.",
        "who": "Farmers registered with a participating mandi.",
        "link": "https://enam.gov.in",
    },
]


PAGES = [
    {"title": "Crop Guide", "url": "/guide", "keywords": "crop seed recommendation guide wheat rice cotton soybean"},
    {"title": "Disease Detection", "url": "/disease", "keywords": "disease leaf blight detection tomato photo"},
    {"title": "Weather", "url": "/weather", "keywords": "weather rain temperature forecast humidity uv soil"},
    {"title": "Market Price", "url": "/price", "keywords": "price market mandi rate msp"},
    {"title": "Government Schemes", "url": "/schemes", "keywords": "scheme government subsidy loan insurance kisan"},
    {"title": "About Us", "url": "/about", "keywords": "about contact us help"},
]

@app.route("/search")
def search():
    q = request.args.get("q", "").strip().lower()
    if not q:
        return redirect(url_for("home"))
    for p in PAGES:
        if q in p["title"].lower() or q in p["keywords"]:
            return redirect(p["url"])          # first match wins
    for s in SCHEMES:
        if q in s["name"].lower() or q in s["benefit"].lower():
            return redirect(url_for("schemes"))
    return redirect(url_for("home"))



@app.route("/")
def home():
    return render_template("home.html",schemes=SCHEMES)

@app.route("/price")
def price():
    return render_template("price.html",schemes=SCHEMES)



@app.route("/guide")
def guide():
    return render_template("guide.html")



@app.route("/disease",methods=["GET","POST"])
def disease():
    if request.method == "GET":
        return render_template("disease.html", result=None, error=None)
    file=request.files.get("leaf")
    crop=request.form.get("crop")

    if not file or file.filename=="":
        return render_template("disease.html",error="Please choose a photo")
    if file.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        return render_template("disease.html", result=None, error="Use a JPG or PNG photo")

    name = uuid.uuid4().hex + "_" + secure_filename(file.filename)
    path = os.path.join("static/uploads", name)
    file.save(path)

    feats = extract_features(path)
    if feats is None:
        return render_template("disease.html", result=None, error="Could not read the image")

    row = pd.DataFrame([feats])[columns]  # same columns, same order as training
    X = scaler.transform(row) if uses_scaler else row

    probs = model.predict_proba(X)[0]
    idx = probs.argmax()
    label = model.classes_[idx]
    confidence = round(probs[idx] * 100, 1)

    detected_crop = label.split("___")[0]
    disease_name = label.split("___")[1].replace("_", " ")

    warning = None
    if confidence < 50:
        warning = "Not sure. Please upload a clearer, close-up photo of one leaf."
    elif crop and crop.lower() != detected_crop.lower():
        warning = f"You selected {crop}, but the photo looks like {detected_crop}."

    info = DISEASE_INFO.get(label, {})
    result = {
        "image": name, "crop": detected_crop, "disease": disease_name,
        "confidence": confidence, "warning": warning,
        "cause": info.get("cause", "Not available yet"),
        "symptoms": info.get("symptoms", "Not available yet"),
        "treatment": info.get("treatment", "Not available yet"),
        "prevention": info.get("prevention", "Not available yet"),
    }
    return render_template("disease.html", result=result, error=None)

def get_db():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME"),
        port=int(os.getenv("DB_PORT", 3306)),
        ssl_ca=os.path.join(os.path.dirname(__file__), "ca.pem"),
        connection_timeout=10,
        use_pure=True,
    )

@app.route('/contact', methods=['POST'])
def contact():
    name = request.form['name']
    email = request.form['email']
    message = request.form['message']
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
                CREATE TABLE IF NOT EXISTS contact_messages (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100),
                    email VARCHAR(150),
                    message TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
        cursor.execute(
        "INSERT INTO contact_messages (name, email, message) VALUES (%s, %s, %s)",
        (name, email, message))
        conn.commit()
        cursor.close()
        conn.close()
    except mysql.connector.Error as e:
        print("DB error:", e)
        return "Could not save your message.", 500
    return "Your message has been sent successfully!"

@app.route("/about")
def about():
    return render_template("about.html")


def describe(code):
    if code == 0: return "Clear sky"
    if code == 1: return "Mainly clear"
    if code == 2: return "Partly cloudy"
    if code == 3: return "Cloudy"
    if code in (45, 48): return "Fog"
    if 51 <= code <= 67 or 80 <= code <= 82: return "Rain"
    if 71 <= code <= 77: return "Snow"
    if code >= 95: return "Thunderstorm"
    return "Cloudy"


@app.route("/weather")
def weather():
    city=request.args.get("city")
    print(city)
    if not city:  # first visit: nothing typed yet
        return render_template("weather.html", data=None, error=None)
    geo=requests.get("https://geocoding-api.open-meteo.com/v1/search",params={"name":city,"count":1},timeout=10).json()
    if "results" not in geo:
        return render_template("weather.html", data=None, error="City not found")
    print(geo)
    place=geo["results"][0]
    data=requests.get("https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,uv_index_max,weather_code",
                "hourly": "soil_moisture_0_to_1cm,uv_index",
                "timezone": "auto",
                "forecast_days": 7,
            },timeout=10).json()
    print(data)
    d = data["daily"]
    if "daily" not in data:
        print("Open-Meteo error:", data)
        return render_template("weather.html", data=None, error="Weather service is busy. Please try again.")

    # 7-day list
    days = []
    for i in range(len(d["time"])):
        day = datetime.strptime(d["time"][i], "%Y-%m-%d")
        days.append({
            "name": day.strftime("%a"),
            "max": round(d["temperature_2m_max"][i]),
            "min": round(d["temperature_2m_min"][i]),
            "rain": d["precipitation_probability_max"][i],
            "uv": round(d["uv_index_max"][i]),
            "cond": describe(d["weather_code"][i]),
        })

    # UV and soil for the current hour
    uv = None
    soil = None


    alerts=[]
    rain_next=max(d["precipitation_probability_max"][:2])
    temp_max=d["temperature_2m_max"][0]
    humidity=data["current"]["relative_humidity_2m"]
    if rain_next>= 50:
        alerts.append({"type": "Rain",
                   "text": "Rain likely in the next 24-48 hours. Delay spraying and fertilizer."})
    if temp_max >= 35:
        alerts.append({"type": "Heat",
                   "text": "High temperature. Irrigate early in the morning or in the evening."})
    if humidity >= 70:
        alerts.append({"type": "Disease risk",
                   "text": "Humid weather raises the risk of fungal disease. Check the leaves."})
    if uv is not None and uv >= 8:
        alerts.append({"type": "UV",
                       "text": "Very high UV. Avoid field work at midday."})


    try:
        hour = data["current"]["time"][:13] + ":00"
        idx = data["hourly"]["time"].index(hour)
        uv = round(data["hourly"]["uv_index"][idx], 1)
        soil = round(data["hourly"]["soil_moisture_0_to_1cm"][idx] * 100)
    except (ValueError, TypeError, KeyError):
        pass
    return render_template("weather.html",data=data,
        days=days,
        place=place["name"],
        condition=describe(data["current"]["weather_code"]),
        uv=uv,
        soil=soil,
        error=None,alerts=alerts)


if __name__=="__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))