import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import mlflow
import mlflow.sklearn

# Create MLflow experiment
mlflow.set_experiment("Titanic_Experiment")

with mlflow.start_run():

    # Load dataset
    data = pd.read_csv("data/titanic.csv")

    # Select required columns
    data = data[['Pclass', 'Sex', 'Age', 'Fare', 'Survived']]

    # Handle missing values
    data['Age'] = data['Age'].fillna(data['Age'].median())

    # Convert categorical values
    data['Sex'] = data['Sex'].map({
        'male': 0,
        'female': 1
    })

    # Features and target
    X = data[['Pclass', 'Sex', 'Age', 'Fare']]
    y = data['Survived']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Train model
    model = RandomForestClassifier()

    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)

    # Log metric
    mlflow.log_metric("accuracy", accuracy)

    # Save model
    joblib.dump(model, "model.pkl")

    # Log model in MLflow
    mlflow.sklearn.log_model(model, "model")