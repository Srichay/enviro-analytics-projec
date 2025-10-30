from flask import Flask, render_template, request, redirect, url_for, session
from datetime import datetime, timedelta
import catboost
from twilio.rest import Client
import os

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'replace-this-in-production')

# Twilio credentials read from environment variables for safety
TWILIO_ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID')
TWILIO_AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN')
TWILIO_PHONE_NUMBER = os.environ.get('TWILIO_PHONE_NUMBER')

def send_sms(phone, message):
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER,
            to=phone
        )
        print("SMS sent to", phone)
    except Exception as e:
        print("SMS Error:", e)

# Load trained CatBoost models
aqi_model = catboost.CatBoostRegressor()
vehicle_model = catboost.CatBoostRegressor()
aqi_model.load_model('models/catboost_aqi.cbm')
vehicle_model.load_model('models/catboost_vehicle.cbm')

@app.route('/')
def index():
    alerts = session.get('alerts', [])
    return render_template('index.html', alerts=len(alerts))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        session['user'] = email
        session['alerts'] = []
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route("/predict-aqi", methods=["POST"])
def predict_aqi():
    features = [
        float(request.form['pm25']),
        float(request.form['pm10']),
        float(request.form['so2']),
        float(request.form['co']),
        float(request.form['no2']),
        float(request.form['o3']),
        float(request.form['temperature']),
        float(request.form['humidity'])
    ]
    prediction = aqi_model.predict([features])[0]
    return f"Predicted AQI: {prediction:.2f}"

@app.route("/predict-vehicle-emission", methods=["POST"])
def predict_vehicle_emission():
    features = [
        float(request.form['engine_size']),
        int(request.form['fuel_type']),
        int(request.form['transmission']),
        float(request.form['city_l100km']),
        float(request.form['hwy_l100km']),
        float(request.form['comb_l100km'])
    ]
    prediction = vehicle_model.predict([features])[0]
    return f"Predicted CO2 Emissions: {prediction:.2f} g/km"

@app.route('/aqi', methods=['GET', 'POST'])
def aqi():
    prediction = None
    if request.method == 'POST':
        features = [
            float(request.form['pm25']),
            float(request.form['pm10']),
            float(request.form['so2']),
            float(request.form['co']),
            float(request.form['no2']),
            float(request.form['o3']),
            float(request.form['temperature']),
            float(request.form['humidity'])
        ]
        aqi_val = aqi_model.predict([features])[0]
        prediction = round(aqi_val)
        if prediction >= 150:
            session.setdefault('alerts', []).append(f"High AQI Alert! ({prediction})")
            if 'phone' in session and session['phone']:
                send_sms(session['phone'], f"ALERT: AQI very high ({prediction})!")
    return render_template('aqi.html', prediction=prediction)

@app.route('/vehicle_emission', methods=['GET', 'POST'])
def vehicle_emission():
    result = None
    friendly_cert = None
    cert_expiry = None
    if request.method == 'POST':
        engine_size = float(request.form.get('engine_size'))
        fuel_type = int(request.form.get('fuel_type'))
        transmission = int(request.form.get('transmission'))
        city_l = float(request.form.get('city_l100km'))
        hwy_l = float(request.form.get('hwy_l100km'))
        comb_l = float(request.form.get('comb_l100km'))
        features = [engine_size, fuel_type, transmission, city_l, hwy_l, comb_l]
        pred = vehicle_model.predict([features])[0]
        result = f"Predicted CO2 Emissions: {pred:.2f} g/km"
    return render_template('vehicle_emission.html', result=result, friendly_cert=friendly_cert)

@app.route('/alerts', methods=['GET', 'POST'])
def alerts():
    alerts_list = session.get('alerts', [])
    expiry = session.get('cert_expiry')
    phone = session.get('phone')
    if expiry and phone:
        try:
            expiry_date = datetime.strptime(expiry, '%Y-%m-%d').date()
            today = datetime.today().date()
            days_left = (expiry_date - today).days
            if 0 < days_left <= 7:
                msg = f"Certificate expiring in {days_left} days!"
                alerts_list.append(msg)
                send_sms(phone, msg)
            elif days_left == 0:
                msg = "Certificate expires today! Renew immediately."
                alerts_list.append(msg)
                send_sms(phone, msg)
            elif days_left < 0:
                msg = "Certificate has expired! Update now."
                alerts_list.append(msg)
                send_sms(phone, msg)
        except Exception as e:
            alerts_list.append(f"SMS error: {e}")
    return render_template('alerts.html', alerts=alerts_list)

@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if request.method == 'POST':
        session['phone'] = request.form['phone']
        session['cert_expiry'] = request.form['cert_expiry']
        session.setdefault('alerts', []).append("Profile updated!")
        send_sms(session['phone'], f"Thanks for registering for alerts at Enviro Analytics!")
        return redirect(url_for('alerts'))
    return render_template('profile.html',
        phone=session.get('phone', ''),
        cert_expiry=session.get('cert_expiry', '')
    )

@app.route('/graphs')
def graphs():
    return render_template('graphs.html')

@app.route('/resources')
def resources():
    return render_template('resources.html')

if __name__ == '__main__':
    app.run(debug=True)
