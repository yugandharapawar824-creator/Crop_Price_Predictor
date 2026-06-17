import pandas as pd
import numpy as np
import datetime

# Crops and their typical baseline wholesale price per quintal (100kg) in INR
# Based on historical Indian market baselines
CROPS = {
    'Wheat': {'base': 2300, 'volatility': 0.1, 'season_peak': 5},    # Peak price around May
    'Rice': {'base': 2900, 'volatility': 0.15, 'season_peak': 10},  # Peak around Oct
    'Cotton': {'base': 6300, 'volatility': 0.2, 'season_peak': 11},   # High volatility
    'Sugarcane': {'base': 350, 'volatility': 0.05, 'season_peak': 3}, # Stable, peak in March
    'Gram (Chana)': {'base': 5400, 'volatility': 0.18, 'season_peak': 4},
    'Onion': {'base': 1800, 'volatility': 0.35, 'season_peak': 11},    # Highly volatile, peaks around Nov/Dec
    'Tomato': {'base': 2500, 'volatility': 0.40, 'season_peak': 8}     # Very volatile, peaks around Aug/Sept
}

start_date = datetime.datetime(2020, 1, 1)
end_date = datetime.datetime.today()

data = []
current_date = start_date

while current_date <= end_date:
    month = current_date.month
    day = current_date.day
    
    # Introduce macro features
    # Weather Index: Higher in monsoon months (Jun-Sep)
    if 6 <= month <= 9:
        weather_index = np.random.uniform(0.6, 1.0)
    else:
        weather_index = np.random.uniform(0.2, 0.6)
        
    # Demand Index: General random walk representing macro demand
    year_progression = current_date.year - 2020
    inflation_factor = 1.0 + (year_progression * 0.05) 
    global_demand = np.random.uniform(0.4, 0.9)
    
    for crop, props in CROPS.items():
        base = props['base']
        volatility = props['volatility']
        peak_month = props['season_peak']
        
        # Determine seasonal cycle (prices are higher right before harvest / low supply)
        month_diff = min(abs(month - peak_month), 12 - abs(month - peak_month))
        season_modifier = 1.0 + ((6 - month_diff) / 6.0) * 0.2 # up to 20% seasonal bump
        
        # Calculate final price
        noise = np.random.normal(0, volatility)
        price = base * inflation_factor * season_modifier * (1 + noise)
        
        # Historical "Sell Score" (0.0 to 1.0). If the price is abnormally high compared to moving average, it's 1.0
        # A simple linear heuristic:
        theoretical_max = base * inflation_factor * 1.3
        score = min(max(price / theoretical_max, 0.0), 1.0)
        
        data.append({
            'date': current_date.strftime('%Y-%m-%d'),
            'month': month,
            'day': day,
            'crop': crop,
            'weather_index': round(weather_index, 3),
            'demand_index': round(global_demand, 3),
            'wholesale_price_inr': round(price, 2),
            'historical_score': round(score, 3)
        })

    current_date += datetime.timedelta(days=1)

df = pd.DataFrame(data)
df.to_csv('historical_indian_crops.csv', index=False)
print(f"Generated {len(df)} historical Indian crop records to train the real model.")
