
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Connect to MLflow running on the Windows host
mlflow.set_tracking_uri("http://host.docker.internal:5000")

mlflow.set_experiment("Iris_Classification")

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create model
model = LogisticRegression(max_iter=200)

# Start MLflow run
with mlflow.start_run():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    # Log parameters and metrics
    mlflow.log_param("model", "Logistic Regression")
    mlflow.log_param("dataset", "Iris")
    mlflow.log_metric("accuracy", accuracy)

    # Save model
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        input_example=X_train[:5]
    )

    print("Training completed!")
    print("Accuracy:", accuracy)

print("MLflow tracking completed!")
