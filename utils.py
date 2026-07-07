"""Utility helpers for the speech-based gender recognition Streamlit app."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

# Base directory for this project.
BASE_DIR = Path(__file__).resolve().parent

# Feature names expected by the trained model.
FEATURE_COLUMNS = [
    "meanfreq",
    "sd",
    "median",
    "Q25",
    "Q75",
    "IQR",
    "skew",
    "kurt",
    "sp.ent",
    "sfm",
    "mode",
    "centroid",
    "peakf",
    "meanfun",
    "minfun",
    "maxfun",
    "meandom",
    "mindom",
    "maxdom",
    "dfrange",
    "modindx",
]

# Friendly descriptions for each acoustic feature.
FEATURE_DESCRIPTIONS = {
    "meanfreq": "Average frequency of the voice signal",
    "sd": "Standard deviation of the frequency",
    "median": "Median frequency",
    "Q25": "25th percentile of the frequency",
    "Q75": "75th percentile of the frequency",
    "IQR": "Interquartile range",
    "skew": "Skewness of the signal",
    "kurt": "Kurtosis of the signal",
    "sp.ent": "Spectral entropy",
    "sfm": "Spectral flatness measure",
    "mode": "Mode frequency",
    "centroid": "Spectral centroid",
    "peakf": "Peak frequency",
    "meanfun": "Average fundamental frequency",
    "minfun": "Minimum fundamental frequency",
    "maxfun": "Maximum fundamental frequency",
    "meandom": "Average dominant frequency",
    "mindom": "Minimum dominant frequency",
    "maxdom": "Maximum dominant frequency",
    "dfrange": "Range of dominant frequency",
    "modindx": "Modulation index",
}


class ModelArtifactManager:
    """Loads the saved model and scaler and performs inference."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir or BASE_DIR).resolve()
        self.model_path = self.base_dir / "gender_model.pkl"
        self.scaler_path = self.base_dir / "scaler.pkl"
        self.fallback_model_path = self.base_dir.parent / "gender_model.pkl"
        self.fallback_scaler_path = self.base_dir.parent / "scaler.pkl"
        self.model: Any | None = None
        self.scaler: Any | None = None
        self.error: str | None = None
        self.model_name = "gender_model.pkl"
        self.algorithm = "Unknown"
        self.n_features = len(FEATURE_COLUMNS)

    def _resolve_path(self, primary: Path, fallback: Path) -> Path | None:
        """Return the first available model/scaler path."""
        if primary.exists():
            return primary
        if fallback.exists():
            return fallback
        return None

    def load(self) -> "ModelArtifactManager":
        """Load model artifacts and cache them in memory."""
        if self.model is not None and self.scaler is not None:
            return self

        model_path = self._resolve_path(self.model_path, self.fallback_model_path)
        scaler_path = self._resolve_path(self.scaler_path, self.fallback_scaler_path)

        if model_path is None or scaler_path is None:
            self.error = (
                "Required model files were not found. Make sure gender_model.pkl and "
                "scaler.pkl are present in the project folder."
            )
            raise FileNotFoundError(self.error)

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.model_name = model_path.name
            self.algorithm = type(self.model).__name__
            self.n_features = int(getattr(self.model, "n_features_in_", len(FEATURE_COLUMNS)))
            self.error = None
            return self
        except Exception as exc:  # pragma: no cover - defensive path
            self.error = f"Unable to load the model artifacts: {exc}"
            raise RuntimeError(self.error) from exc

    def validate_feature_values(self, values: dict[str, float]) -> tuple[bool, str | None]:
        """Ensure all feature values are present and numeric."""
        for feature in FEATURE_COLUMNS:
            if feature not in values:
                return False, f"Missing feature: {feature}"
            value = values[feature]
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return False, f"The value for {feature} is invalid."
            try:
                float(value)
            except (TypeError, ValueError):
                return False, f"The value for {feature} must be numeric."
        return True, None

    def _prepare_feature_matrix(self, values: dict[str, float]) -> np.ndarray:
        """Convert the user-entered values into the shape expected by the loaded model."""
        self.load()
        compatible_features = list(FEATURE_COLUMNS)
        if self.n_features < len(FEATURE_COLUMNS):
            compatible_features = [feature for feature in FEATURE_COLUMNS if feature != "peakf"]
            if len(compatible_features) != self.n_features:
                compatible_features = FEATURE_COLUMNS[: self.n_features]

        if len(compatible_features) != self.n_features:
            raise ValueError(
                f"The loaded model expects {self.n_features} features, but the app could not map the input shape automatically."
            )

        frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        compatible_frame = frame[compatible_features]
        return compatible_frame.to_numpy(dtype=float)

    def predict(self, values: dict[str, float]) -> tuple[str, float | None, dict[str, float] | None]:
        """Scale the input values, run inference, and return the label plus confidence."""
        self.load()
        valid, message = self.validate_feature_values(values)
        if not valid:
            raise ValueError(message)

        features = self._prepare_feature_matrix(values)
        scaled = self.scaler.transform(features)

        prediction = int(self.model.predict(scaled)[0])
        predicted_label = self.class_to_label(prediction)

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(scaled)[0]
            classes = getattr(self.model, "classes_", [0, 1])
            class_labels = [self.class_to_label(int(cls)) for cls in classes]
            confidence_dict = {
                label: float(probability)
                for label, probability in zip(class_labels, probabilities)
            }
            confidence = float(max(confidence_dict.values()))
            return predicted_label, confidence, confidence_dict

        return predicted_label, None, None

    def class_to_label(self, class_value: int) -> str:
        """Convert the encoded model class into the human-readable label."""
        if int(class_value) == 0:
            return "Female"
        if int(class_value) == 1:
            return "Male"
        return str(class_value)

    def feature_importance(self) -> list[tuple[str, float]] | None:
        """Return feature importance pairs when the model exposes them."""
        self.load()
        if not hasattr(self.model, "feature_importances_"):
            return None
        importances = list(self.model.feature_importances_)
        return list(zip(FEATURE_COLUMNS, importances))


class PredictionHistoryManager:
    """Stores predictions in a CSV file and exposes them for display/download."""

    def __init__(self, history_path: str | Path | None = None) -> None:
        self.history_path = Path(history_path or BASE_DIR / "prediction_history.csv")

    def load_history(self) -> pd.DataFrame:
        """Read the history CSV if it exists; otherwise return an empty table."""
        if self.history_path.exists():
            return pd.read_csv(self.history_path)
        return pd.DataFrame(columns=["timestamp", "prediction", "confidence", "feature_values"])

    def append(self, record: dict[str, Any]) -> pd.DataFrame:
        """Append a new prediction record and return the updated history."""
        history = self.load_history()
        history.loc[len(history)] = record
        history.to_csv(self.history_path, index=False)
        return history

    def export_csv_bytes(self) -> bytes:
        """Return the history as CSV bytes for Streamlit download buttons."""
        return self.load_history().to_csv(index=False).encode("utf-8")
