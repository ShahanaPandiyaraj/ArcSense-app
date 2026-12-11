"""Train on SIMULATED phase voltages and save model.joblib."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from features import FEATURES, sequence_features

rng = np.random.default_rng(42)


def sample(kind):
    mags = rng.normal(230, 7, 3)
    angles = np.array([0, -120, 120]) + rng.normal(0, 2, 3)
    phase = rng.integers(3)
    if kind == "break":          # dead or weakly back-fed phase
        mags[phase] = rng.uniform(0, 150)
        angles[phase] += rng.normal(0, 25)
    elif kind == "sag":          # all phases dip together
        mags *= rng.uniform(0.7, 0.95)
    elif kind == "unbalance":    # heavy single-phase load
        mags[phase] *= rng.uniform(0.82, 0.95)
    return sequence_features(mags, angles)


kinds = ["normal"] * 1000 + ["sag"] * 500 + ["unbalance"] * 500 + ["break"] * 2000
X = pd.DataFrame([sample(k) for k in kinds], columns=FEATURES)
y = np.array([int(k == "break") for k in kinds])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42).fit(X_tr, y_tr)
print(classification_report(y_te, model.predict(X_te), digits=3))
joblib.dump(model, "model.joblib", compress=3)
