import bentoml
import joblib
import numpy as np
from typing import Dict

# Load trained model
model = joblib.load("model.pkl")

# Create BentoML service
@bentoml.service
class TitanicClassifier:

    @bentoml.api
    def predict(self, input_data: Dict):

        data = np.array([[
            input_data["Pclass"],
            input_data["Sex"],
            input_data["Age"],
            input_data["Fare"]
        ]])

        prediction = model.predict(data)

        return {
            "prediction": int(prediction[0])
        }