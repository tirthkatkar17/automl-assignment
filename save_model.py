import bentoml
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Save model into BentoML
bentoml.sklearn.save_model(
    "titanic_model",
    model
)

print("Model saved successfully in BentoML")