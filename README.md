# Bus 23 Delay Predictor

Predicts arrival delays on Oslo's Bus Route 23, 30 minutes ahead based on current weather, traffic, time, and location.
Built as the artifact for my Bachelor thesis in Applied Data Science at Noroff University College.

**Live dashboard:** [bus23-delay-dashboard.streamlit.app](https://bus23-delay-dashboard.streamlit.app)
**Tableau:** (https://public.tableau.com/app/profile/paola.egeberg/viz/dashboard_17755053909430/Dashboard1?publish=yes)

## Author
**Paola Marianne Sunde Egeberg**
Bachelor in Applied Data Science, Noroff University College
April 2026

## What the dashboard does

The user input is: 

*Location : insert bus stop and direction
*Time : time right now (this cant be edit)
*Weather : insert sunny, cloudy, raining, snowing, foggy
*Traffic : insert if traffic is light, normal, heavy, severe

It then loads from the Random Forest models (route × zone × day type) to run a 30-minute-ahead delay prediction. 

## What is the purpose?

The purpose of this Streamlit app is to create a practical and valuable information for passengers travelling on bus route 23 to predict
if the bus is delayed in 30 minutes. Passengers will benefit from knowing delays ahead of time to have the opportunity to plan
differently. 

## Project structure

bus23-dashboard/
├── app.py                 # main app
├── requirements.txt       # few dependencies or tech stack was kept based on the import libraries
├── models/
│   ├── features.pkl       # 16 features
│   ├── lysaker/           # 6 RF models for the Lysaker direction
│   └── simensbraten/      # 6 RF models for the Simensbråten direction
└── README.md

## Tech stack
- Python 3.11
- Streamlit 1.56
- scikit-learn 1.7.2
- pandas, numpy, joblib


## This app was created in the VStudio code ..

To set up the environment locally in Windows, the terminal was opened and typed:

python -m venv .venv
.\.venv\Scripts\Activate.ps1     

pip install -r requirements.txt

## To view the dashboard, then type:

streamlit run app.py


The dashboard opens at `http://localhost:8501`.


## Models selection and Limitations
The dashboard does not deploy the LSTM model, although LSTM achieved the highest
overall performance in Chapter 4,  because TensorFlow could not be reliably run on
the local development environment. Random Forest (RF 100/10 with delay history) was selected for this demo. This was the better alternative due to its strong performance in the results, and faster inference in the local computer.


