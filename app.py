from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import datetime
import random
import json
import os
import math

from model import PredictionEngine

app = Flask(__name__)
CORS(app)

ml_engine = PredictionEngine()

MONGO_URI = "mongodb://localhost:27017/"
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    db = client['crop_predictor_db']
    price_records = db['price_records']
    client.server_info()
    db_connected = True
except Exception as e:
    print(f"Warning: MongoDB not running locally.")
    db_connected = False

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
    lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
    
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

@app.route('/api/prediction', methods=['GET'])
def get_prediction():
    now = datetime.datetime.now()
    month = now.month
    day = now.day
    current_weather = random.uniform(0.3, 0.9)
    current_demand = random.uniform(0.5, 1.0)
    
    lat = request.args.get('lat', type=float)
    lon = request.args.get('lon', type=float)
    crop = request.args.get('crop', default='Wheat', type=str)

    prediction_result = ml_engine.predict(crop, month, day, current_weather, current_demand)
    
    nearest_market = None
    if lat is not None and lon is not None:
        try:
            with open('markets.json', 'r') as f:
                markets = json.load(f)
            min_dist = float('inf')
            closest = None
            for m in markets:
                dist = haversine(lat, lon, m['latitude'], m['longitude'])
                if dist < min_dist:
                    min_dist = dist
                    closest = m
            if closest:
                # Calculate localized price based on standard variance and specific regional multiplier
                base_mandi_price = prediction_result['estimated_price_inr']
                regional_multiplier = closest.get('price_multiplier', 1.0)
                
                # Add minor daily randomness mimicking real life local deviations (+- 2%)
                local_variance = int(base_mandi_price * random.uniform(-0.02, 0.02))
                mandi_price = int(base_mandi_price * regional_multiplier) + local_variance

                nearest_market = {
                    "name": closest['name'],
                    "city": closest['city'],
                    "state": closest['state'],
                    "distance_km": round(min_dist, 1),
                    "estimated_mandi_price_inr": mandi_price
                }
        except Exception as e:
            print(f"Market search failed: {e}")

    prediction_result['nearest_market'] = nearest_market
    return jsonify(prediction_result), 200

@app.route('/api/markets', methods=['GET'])
def get_markets():
    try:
        with open('markets.json', 'r') as f:
            markets = json.load(f)
            
        target_state = request.args.get('state', default='Maharashtra', type=str)
        filtered_markets = [m for m in markets if m['state'].lower() == target_state.lower()]
        
        # Pull identical algorithm variance to keep prices accurately matched to today's query
        now = datetime.datetime.now()
        month = now.month
        day = now.day
        current_weather = random.uniform(0.3, 0.9)
        current_demand = random.uniform(0.5, 1.0)
        
        crops = ['Wheat', 'Rice', 'Cotton', 'Sugarcane', 'Gram (Chana)', 'Onion', 'Tomato']
        
        # Pre-calculate master national base prices
        base_prices = {}
        for c in crops:
            res = ml_engine.predict(c, month, day, current_weather, current_demand)
            base_prices[c] = res['estimated_price_inr']

        for m in filtered_markets:
            multiplier = m.get('price_multiplier', 1.0)
            prices = {}
            for c in crops:
                # Add +- 1% daily randomness exclusively for this location map variance
                noise = int(base_prices[c] * random.uniform(-0.01, 0.01))
                prices[c] = int(base_prices[c] * multiplier) + noise
            m['prices'] = prices
            
        return jsonify(filtered_markets), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    crop = request.args.get('crop', default='Wheat', type=str)
    try:
        historical_data = ml_engine.get_historical_prices(crop, days=30)
        forecast_data = ml_engine.get_future_forecast(crop, days=15)
        
        # Interlock the two arrays seamlessly for Recharts visually
        if historical_data:
            last_hist = historical_data[-1]
            last_hist['forecast_price'] = last_hist['price']
            
        combined_data = historical_data + forecast_data
        
        return jsonify(combined_data), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/records', methods=['POST'])
def add_record():
    if not db_connected:
        return jsonify({"error": "Database not connected."}), 503

    data = request.json
    if not data or 'crop' not in data or 'price' not in data:
        return jsonify({"error": "Missing required fields: crop, price"}), 400

    record = {
        "crop": data['crop'],
        "price": data['price'],
        "timestamp": datetime.datetime.now()
    }
    price_records.insert_one(record)
    return jsonify({"message": "Record successfully saved.", "id": str(record['_id'])}), 201

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
