# ArcSense-app
Streamlit app that estimates LT line break probability from three-phase voltages, using symmetrical components and a Random Forest trained on simulated data.
# ArcSense: LT Line Break Detection Demo

An interactive web app that estimates whether a low-tension (LT) line has broken, based on three-phase voltage magnitudes and angles.

## Features
- Preset scenarios: healthy line, broken phase, voltage sag, unbalanced load
- Symmetrical component features (V0, V1, V2)
- Random Forest probability prediction

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `app.py`: web interface
- `features.py`: symmetrical component calculation
- `train.py`: data simulation and model training
- `model.joblib`: saved model

## Limitations
Trained and tested only on simulated data. The near-perfect score reflects cleanly separable simulations, not field accuracy. Not for safety decisions.
