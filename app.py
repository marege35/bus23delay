import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime
from zoneinfo import ZoneInfo

#to get the current time oslo time automatically
now = datetime.now(ZoneInfo("Europe/Oslo"))


#CONFIGIGURATIONS-AND-DATA-LOADING
st.set_page_config(page_title="Bus 23 Delay Predictor", layout="wide")
Features = joblib.load("models/features.pkl")
lookback_steps = 24
east_line = "models/simensbråten"
if not os.path.exists(east_line):
    east_line = "models/simensbraten"


#creating the stop to sensor and zone segmentation
eastside_ring3_stops = ['Simensbråten', 'Lyngveien', 'Benveien', 'Oluf Onsums vei']
westside_ring3_stops = ['Lysakerlokket','Lysaker brygge','Strandveien','Lysaker bru','CC vest','Lilleaker','Vækerøveien', 'Blokkajordet']

#this part is taken from the one of the ML model when setting the features and assigning stops to sensors
stop_to_sensor = {'Radiumhospitalet': 'Ullern', 'Montebelloveien': 'Ullern', 'Husebyveien': 'Smestad', 'Smestad': 'Smestad',
    'Risalléen': 'Smestad', 'Gaustad': 'Gaustad', 'Ullevål stadion': 'Gaustad', 'Berg': 'Gaustad',
    'Tåsen senter': 'Nydalsbrua', 'Bergrådveien': 'Nydalsbrua','Nydalen stasjon': 'Nydalsbrua',
    'Lillo terrasse': 'Nydalsbrua', 'Storo': 'Nydalsbrua', 'Grefsen stasjon': 'Nydalsbrua',
    'Sinsenkrysset': 'Teisen', 'Sinsenveien': 'Teisen','Lørenvangen': 'Teisen',
    'Økern T': 'Teisen', 'Ulven torg': 'Teisen', 'Valle Hovin': 'Teisen',
    'Teisenkrysset': 'Teisen', 'Brynsengveien': 'Manglerud','Brynseng T': 'Manglerud',
    'Høyenhall T': 'Manglerud', 'Manglerud T': 'Manglerud', 'Ryen T': 'Manglerud',}

zone_1_inside_ring3_stops = list(stop_to_sensor.keys())
all_stops = eastside_ring3_stops  + zone_1_inside_ring3_stops + westside_ring3_stops

def get_zone(stop):
    if stop in eastside_ring3_stops: return 0
    if stop in zone_1_inside_ring3_stops: return 1
    if stop in westside_ring3_stops: return 2
    return None

def get_sensor(stop):
    return stop_to_sensor.get(stop, None)

stop_sequence = {"Simensbråten": 2, "Lyngveien": 3, "Benveien": 4, "Oluf Onsums vei": 5,
    "Ryen T": 6, "Manglerud T": 7, "Høyenhall T": 8, "Brynseng T": 9,
    "Brynsengveien": 10, "Teisenkrysset": 11, "Valle Hovin": 12,
    "Ulven torg": 13, "Økern T": 14, "Lørenvangen": 15, "Sinsenveien": 16,
    "Sinsenkrysset": 17, "Grefsen stasjon": 18, "Storo": 19,
    "Lillo terrasse": 20, "Nydalen stasjon": 21, "Bergrådveien": 22,
    "Tåsen senter": 23, "Berg": 24, "Ullevål stadion": 25, "Gaustad": 26,
    "Risalléen": 27, "Smestad": 28, "Husebyveien": 29,
    "Montebelloveien": 30, "Radiumhospitalet": 31,
    "Blokkajordet": 32, "Vækerøveien": 33, "Lilleaker": 34, "CC vest": 35,
    "Lysaker bru": 36, "Strandveien": 37, "Lysaker brygge": 38, "Lysakerlokket": 38,}

# AVERAGES FROM MEAN PATTERNS IN THE REPORT
#the sensor means are based on the average trafic sensor values from Table 4.2 Descriptive Statistics of Hourly Traffic Volume on the Sensor Locations of Ring 3
avg_sensor = {"Gaustad": 1340, "Manglerud": 2070, "Nydalsbrua": 1726, "Smestad": 1312, "Teisen": 1880, "Ullern": 1330,}

#TRAFFIC VOLUME
#multipliers scales the traffic sensor values that the model receive to reflect the current traffic conditions
#reg_delay is a rough estimate of the current delay based on the traffic level
#traffic volume below is from Table A.2 Average Bus Delay by Traffic Volume Intervals
traf_vol = {"Light":   {"reg_delay": {"Lysaker": 1.92, "Simensbråten": 1.01}, "label": "0–900 vehicles/hour"},
    "Normal":  {"reg_delay": {"Lysaker": 3.43, "Simensbråten": 2.40}, "label": "900–1800 vehicles/hour"},
    "Heavy":   {"reg_delay": {"Lysaker": 5.56, "Simensbråten": 5.06}, "label": "1800–2700 vehicles/hour"},
    "Severe":  {"reg_delay": {"Lysaker": 5.51, "Simensbråten": 9.21}, "label": "2700+ vehicles/hour"},}


# Weather categories based on the x features: some values are 0 depending on the weather
#trying to justify the choice of max temperature in norway is 22 degrees on a sunny clear sky by(max+min/2)
#hard to set cloudy with a precipitation value of 0 because a cloudy weather can get unpredictable  (mean+min/2)
weather = {"Sunny / Clear": {"Max_temperature": 22.0, "Precipitation": 0.0, "Snow_depth": 0.0, "Min_visibility": 75000,},
    "Cloudy": {"Max_temperature": 12.0, "Precipitation": 1.5, "Snow_depth":  0.0, "Min_visibility": 41159,},
    "Rainy": {"Max_temperature":  4.5, "Precipitation": 6.3,  "Snow_depth": 0.0, "Min_visibility": 27971,},
    "Snowy": {"Max_temperature": 0,  "Precipitation": 4.0,  "Snow_depth": 5.31, "Min_visibility": 13000,},
    "Foggy": {"Max_temperature":  5.0, "Precipitation": 0.0, "Snow_depth": 2.0, "Min_visibility":  1500,},}

#stop sequence, value on the right is lysaker, value on the left is simensbraten. From Table A.1: Average Bus Delay by Stop Sequence Along the Route
stop_seq_delay = {2: (1.94, 2.22), 3: (1.96, 2.20), 4: (2.08, 1.85), 5: (2.47, 2.28),
    6: (2.55, 2.46), 7: (2.47, 2.40), 8: (2.31, 2.51), 9: (2.76, 2.27),
    10: (3.10, 2.35), 11: (3.08, 2.36), 12: (4.05, 2.61), 13: (3.84, 2.97),
    14: (3.87, 2.60), 15: (3.94, 2.60), 16: (4.30, 3.09), 17: (4.66, 2.67),
    18: (4.79, 2.81), 19: (4.40, 3.07), 20: (4.39, 2.98), 21: (4.68, 3.66),
    22: (4.70, 3.82), 23: (4.76, 3.58), 24: (4.53, 3.68), 25: (4.99, 4.22),
    26: (5.25, 4.08), 27: (5.32, 4.29), 28: (6.00, 5.61), 29: (5.99, 5.51),
    30: (5.62, 5.12), 31: (5.64, 5.45), 32: (6.01, 5.84), 33: (6.59, 5.85),
    34: (6.07, 6.13), 35: (6.67, 6.17), 36: (8.07, 6.19), 37: (None, 6.90),
    38: (None, 8.60),}

#AVERAGE DELAY BY THE TIME PERIODS IN THE APPENDIX REPORT TABLE
def time_period_delay(hour, route):
    if 4 <= hour < 7:
        return ("Early morning (04–07)", 4.81 if route == "Lysaker" else 3.37)
    elif 7 <= hour < 10:
        return ("Late morning (07–10)", 2.88 if route == "Lysaker" else 2.30)
    elif 10 <= hour < 13:
        return ("Midday (10–13)", 4.92 if route == "Lysaker" else 4.74)
    elif 13 <= hour < 18:
        return ("Afternoon (13–18)", 7.08 if route == "Lysaker" else 6.88)
    else:
        return ("Evening (18–23)", 1.52 if route == "Lysaker" else 1.05)

#AVERAGE DELAY DEPENDING ON THE DAY OF THE WEEK LEFT IS LYSAKER AND RIGHT IS SIMENSBATEN
avg_day_delay= {1: (4.95, 4.23), 2: (5.33, 4.80), 3: (5.41, 4.84), 4: (5.29, 4.78), 5: (4.05, 3.42), 6: (2.64, 2.37), 7: (1.56, 1.18),}
DAYS = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}


#AVERAGE DELAY BY MONTH WHERE ON THE LEFT IS LYSAKER AND ON THE RIGHT IS SIMENSBRATEN
avg_mo_delay = {1: (1.92, 1.55), 2: (2.22, 1.80), 3: (2.02, 1.87), 4: (3.14, 2.79), 5: (6.27, 5.55), 6: (6.08, 5.06), 7: (2.26, 1.75), 8: (5.32, 4.76), 9: (5.29, 4.67), 10: (5.51, 4.94), 11: (5.54, 5.09), 12: (6.04, 5.45),}
maand = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June", 7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December"}

#CHOOSE THE ROUTE PLEASE:
def get_route_delay(tup, route):
    return tup[0] if route == "Lysaker" else tup[1]

# MODEL LOADING
@st.cache_resource
def load_model(route, zone, day_type):
    if route == "Lysaker":
        path = f"models/lysaker/rf_model_zone{zone}_{day_type}.pkl"
    else:
        path = f"{east_line}/rf_simensbr_zone{zone}_{day_type}.pkl"
    return joblib.load(path)

##########################################################
#LAYOUT AND EMOJI IF ANY FROM https://emojipedia.org/
st.title("Bus Route 23: Predict the Bus Arrival Delay 30 min ahead.")
st.caption("Explore the full data analysis on")
st.markdown("[Tableau Public](https://public.tableau.com/app/profile/paola.egeberg/viz/dashboard_17755053909430/Dashboard1?publish=yes]")
st.markdown("---")
column1, column2 = st.columns(2)

with column1:
    st.subheader("What time?")
    now = datetime.now(ZoneInfo("Europe/Oslo"))
    hour = now.hour
    day_of_week = now.weekday() + 1
    month = now.month
    st.text(f"Hour: {hour}:00 | Day: {now.strftime('%A')} | Month: {now.strftime('%B')}")
    day_type = "weekend" if day_of_week >= 6 else "weekday"
    st.caption(f"Day type: **{day_type}**")


with column2:
    st.subheader("Your current location")
    direction = st.selectbox("Bus direction to:", ["Lysaker", "Simensbråten"])
    route = "Lysaker" if "Lysaker" in direction else "Simensbråten"
    stop = st.selectbox("I am taking the bus from:", sorted(all_stops), index=sorted(all_stops).index("Risalléen"),)
    zone = get_zone(stop)
    sensor = get_sensor(stop)
    zone_names = {0: "Zone 0 - East", 1: "Zone 1 on Ring 3", 2: "Zone 2 - West"}
    info_msg = f"This stop is in **{zone_names[zone]}**"
    if sensor:
        info_msg += f". It is assigned to the nearest traffic sensor at: **{sensor}**"
    st.info(info_msg)

st.markdown("---") #to create a seperation line between the input and output layout
    
#this is the below section where the prediction will be
column3, column4 = st.columns(2)

with column3:
    st.subheader("Weather at the moment")
    weather_choice = st.selectbox("How does the weather look right now?", list(weather.keys()))
    wind = st.slider("Wind gust (m/s)", 0.0, 25.0, 6.0, 0.5,
                     help="Roughly how strong is the wind? Dataset average ≈ 9 m/s.")

with column4:
    st.subheader("Traffic at the moment")
    traffic_level = st.selectbox(
        "How is the traffic feeling?",
        list(traf_vol.keys()),
        index=1,
        help="Light ≈ early morning / late evening. Normal ≈ regular daytime. "
             "Heavy ≈ rush hour. Severe ≈ extreme congestion. Cars are barely moving",)
    traffic_info = traf_vol[traffic_level]

st.markdown("---")

# PREDICTION
if st.button("Predict delay 30 minutes ahead", type="primary", use_container_width=True):
    selected_weather = weather[weather_choice]
    traffic_info = traf_vol[traffic_level]
    recent_delay = traffic_info["reg_delay"][route]
    base = {"arrival_delay_min": recent_delay,
        "hour": hour,
        "dayOfTheWeek": day_of_week,
        "month": month,
        "sequenceNr": stop_sequence.get(stop, 2),
        "Gaustad": avg_sensor["Gaustad"],
        "Manglerud": avg_sensor["Manglerud"],
        "Nydalsbrua": avg_sensor["Nydalsbrua"],
        "Smestad": avg_sensor["Smestad"] ,
        "Teisen": avg_sensor["Teisen"],
        "Ullern": avg_sensor["Ullern"],
        "Max_temperature": selected_weather["Max_temperature"],
        "Precipitation": selected_weather["Precipitation"],
        "Max_wind_gust": wind,
        "Snow_depth": selected_weather["Snow_depth"],
        "Min_visibility": selected_weather["Min_visibility"],}
    
    base_row = np.array([[base[feat] for feat in Features]])
    X = np.tile(base_row, (1, lookback_steps))
    model = load_model(route, zone, day_type)
    prediction = model.predict(X)[0]
    
    #PRED OUTPUT
    st.markdown("## Prediction")
    pcolumn1, pcolumn2 = st.columns([1, 2])
    with pcolumn1:
        st.metric(label="Expected delay (30 min ahead)", value=f"{prediction:.1f} min",)
    with pcolumn2:
        if prediction < 1:
            st.success(f"Bus arrival will be**{stop}**.")
        elif prediction < 3:
            st.info(f"Minor delay is expected at **{stop}**.")
        elif prediction < 6:
            st.warning(f"Moderate delay is expected at **{stop}**.")
        else:
            st.error(f"Huge delay is expected at **{stop}**.")

    #
    seq = stop_sequence.get(stop, 19)
    period_label, period_delay = time_period_delay(hour, route)
    day_delay = get_route_delay(avg_day_delay[day_of_week], route)
    month_delay = get_route_delay(avg_mo_delay[month], route)
    stop_delay_tuple = stop_seq_delay.get(seq, (None, None))
    stop_delay = get_route_delay(stop_delay_tuple, route)
    
    # Average across the 4 historical lookups
    historical_avg = np.mean([v for v in [stop_delay, period_delay, day_delay, month_delay] if v is not None])
    
    st.caption(f"Usually, buses that arrive in 30 min at this time have an average about **{historical_avg:.1f} min** delay at this stop.")