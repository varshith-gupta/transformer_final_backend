from flask import Flask, request, jsonify
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "transformer_models")

# =========================
# LOAD ARTIFACTS
# =========================
fault_model = joblib.load(os.path.join(MODEL_DIR, "transformer_fault_model.pkl"))
health_model = joblib.load(os.path.join(MODEL_DIR, "transformer_health_model.pkl"))
fault_encoder = joblib.load(os.path.join(MODEL_DIR, "fault_encoder.pkl"))
fault_features = joblib.load(os.path.join(MODEL_DIR, "fault_feature_cols.pkl"))
health_features = joblib.load(os.path.join(MODEL_DIR, "health_feature_cols.pkl"))
normal_ref = joblib.load(os.path.join(MODEL_DIR, "normal_reference.pkl"))
spectral_cols = joblib.load(os.path.join(MODEL_DIR, "spectral_cols.pkl"))
temp_cols = joblib.load(os.path.join(MODEL_DIR, "temp_cols.pkl"))
validation_artifacts = joblib.load(os.path.join(MODEL_DIR, "validation_artifacts.pkl"))

# =========================
# HELPERS
# =========================
def build_single_sample_dataframe(sample_dict):
    df_sample = pd.DataFrame([sample_dict])

    for col in spectral_cols:
        if col not in df_sample.columns:
            df_sample[col] = 0.0

    for col in temp_cols:
        if col not in df_sample.columns:
            df_sample[col] = 30.0

    return df_sample


def validate_sample(sample_dict):
    arr = np.array([float(sample_dict.get(c, 0.0)) for c in spectral_cols], dtype=float)

    raw_sum = arr.sum()
    raw_std = arr.std()
    raw_mean = arr.mean()
    raw_cv = raw_std / (raw_mean + 1e-9)

    if np.isnan(arr).any():
        return False, "Invalid spectral values"

    if raw_sum < validation_artifacts["min_raw_sum"]:
        return False, "No sample detected"

    if raw_std < validation_artifacts["min_raw_std"]:
        return False, "No sample detected"

    if raw_cv < validation_artifacts["min_raw_cv"]:
        return False, "No sample detected"

    # Normalize
    arr_norm = arr / max(arr.sum(), 1e-9)

    # Calibrate
    arr_cal = []
    for i, col in enumerate(spectral_cols):
        ref_val = normal_ref[col]
        if ref_val == 0:
            ref_val = 1e-9
        arr_cal.append(arr_norm[i] / ref_val)

    arr_cal = np.array(arr_cal, dtype=float).reshape(1, -1)

    # OOD check
    ref_matrix = np.array(validation_artifacts["spectral_reference_matrix"], dtype=float)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(ref_matrix)
    dist, _ = nn.kneighbors(arr_cal)

    if float(dist[0][0]) > validation_artifacts["ood_distance_threshold"]:
        return False, "Unreliable scan. Please rescan."

    return True, "Valid sample"


def extract_features(df_in):
    X = pd.DataFrame(index=df_in.index)
    s = df_in[spectral_cols].copy()

    low_cols = ["A410", "A435", "A460", "A485", "A510", "A535"]
    mid_cols = ["B560", "B585", "B610", "B645", "B680", "B705"]
    high_cols = ["C730", "C760", "C810", "C860", "C900", "C940"]

    total_sum = s.sum(axis=1) + 1e-9

    X["ESI"] = s[low_cols].sum(axis=1) / total_sum
    X["TI"] = s[mid_cols].sum(axis=1) / total_sum
    X["OI"] = s[high_cols].sum(axis=1) / total_sum

    X["R_435_940"] = s["A435"] / (s["C940"] + 1e-9)
    X["R_435_860_940"] = (s["A435"] + s["A460"]) / (s["C860"] + s["C940"] + 1e-9)
    X["R_940_560"] = s["C940"] / (s["B560"] + 1e-9)
    X["R_low_high"] = s[low_cols].sum(axis=1) / (s[high_cols].sum(axis=1) + 1e-9)
    X["R_mid_high"] = s[mid_cols].sum(axis=1) / (s[high_cols].sum(axis=1) + 1e-9)
    X["R_low_mid"] = s[low_cols].sum(axis=1) / (s[mid_cols].sum(axis=1) + 1e-9)

    X["spec_mean"] = s.mean(axis=1)
    X["spec_std"] = s.std(axis=1)
    X["spec_min"] = s.min(axis=1)
    X["spec_max"] = s.max(axis=1)
    X["spec_range"] = X["spec_max"] - X["spec_min"]
    X["spec_skew"] = s.skew(axis=1)
    X["spec_kurt"] = s.kurtosis(axis=1)

    wl = np.array(
        [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940],
        dtype=float
    )
    values = s.values

    X["centroid"] = (values * wl).sum(axis=1) / (values.sum(axis=1) + 1e-9)
    X["spread"] = np.sqrt(((values - values.mean(axis=1, keepdims=True)) ** 2).mean(axis=1))
    X["global_slope"] = (s["C940"] - s["A410"]) / (940 - 410)
    X["peak_sharpness"] = s.max(axis=1) / (s.mean(axis=1) + 1e-9)

    X["slope_low_mid"] = (s["B560"] - s["A410"]) / (560 - 410)
    X["slope_mid_high"] = (s["C940"] - s["B560"]) / (940 - 560)

    X["diff_low_mid"] = s[low_cols].mean(axis=1) - s[mid_cols].mean(axis=1)
    X["diff_mid_high"] = s[mid_cols].mean(axis=1) - s[high_cols].mean(axis=1)
    X["diff_410_940"] = s["A410"] - s["C940"]
    X["diff_435_760"] = s["A435"] - s["C760"]

    for col in temp_cols:
        X[col] = df_in[col].values

    if "MLX_Obj_C" in df_in.columns:
        X["Temp_x_OI"] = df_in["MLX_Obj_C"] * X["OI"]
        X["Temp_x_TI"] = df_in["MLX_Obj_C"] * X["TI"]
    elif "SHT_Temp" in df_in.columns:
        X["Temp_x_OI"] = df_in["SHT_Temp"] * X["OI"]
        X["Temp_x_TI"] = df_in["SHT_Temp"] * X["TI"]
    else:
        X["Temp_x_OI"] = 0.0
        X["Temp_x_TI"] = 0.0

    return X

# =========================
# ROUTES
# =========================
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "Transformer Final API",
        "status": "running",
        "health_endpoint": "/health",
        "prediction_endpoint": "/predict/transformer"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict/transformer", methods=["POST"])
def predict_transformer():
    try:
        data = request.get_json()

        if not data:
            return jsonify({
                "validSample": False,
                "message": "No JSON payload received"
            }), 400

        # Validate
        is_valid, msg = validate_sample(data)
        if not is_valid:
            return jsonify({
                "validSample": False,
                "message": msg
            })

        # Build dataframe
        df_sample = build_single_sample_dataframe(data)

        for col in spectral_cols + temp_cols:
            df_sample[col] = pd.to_numeric(df_sample[col], errors="coerce").fillna(0.0)

        # Normalize
        spec_sum = df_sample[spectral_cols].sum(axis=1).replace(0, 1e-9)
        df_sample_norm = df_sample.copy()
        df_sample_norm[spectral_cols] = df_sample_norm[spectral_cols].div(spec_sum, axis=0)

        # Calibrate
        df_sample_cal = df_sample_norm.copy()
        for col in spectral_cols:
            ref_val = normal_ref[col]
            if ref_val == 0:
                ref_val = 1e-9
            df_sample_cal[col] = df_sample_cal[col] / ref_val

        # Feature extraction
        X_sample = extract_features(df_sample_cal)

        # Fault prediction
        X_fault = X_sample[fault_features]
        fault_pred_enc = fault_model.predict(X_fault)[0]
        fault_pred = fault_encoder.inverse_transform([fault_pred_enc])[0].strip()

        if hasattr(fault_model, "predict_proba"):
            confidence = float(np.max(fault_model.predict_proba(X_fault)[0]) * 100)
        else:
            confidence = 0.0

        # Health prediction
        X_health = X_sample[health_features]
        health_pred = float(health_model.predict(X_health)[0])
        health_pred = max(0.0, min(100.0, health_pred))

        # Status
        if health_pred >= 80:
            status = "NORMAL"
        elif health_pred >= 50:
            status = "WARNING"
        else:
            status = "CRITICAL"

        # Remaining life
        age_years = float(data.get("ageYears", 5))
        remaining_life = round((health_pred / 100.0) * max(0, 25 - age_years), 2)

        oil_temp = 30.0
        if "MLX_Obj_C" in data:
            oil_temp = float(data.get("MLX_Obj_C", 30))
        elif "SHT_Temp" in data:
            oil_temp = float(data.get("SHT_Temp", 30))

        return jsonify({
            "validSample": True,
            "faultType": fault_pred,
            "transformerHealthIndex": round(health_pred, 2),
            "aiConfidence": round(confidence, 2),
            "systemStatus": status,
            "remainingLifeYears": remaining_life,
            "ageYears": age_years,
            "oilTemperatureC": oil_temp,
            "spectralSignature": [float(data.get(c, 0.0)) for c in spectral_cols]
        })

    except Exception as e:
        return jsonify({
            "validSample": False,
            "message": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)