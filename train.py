import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

mlflow.set_experiment("Iris_Classification")

iris = load_iris()

X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=200)

with mlflow.start_run():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    mlflow.log_param("model", "Logistic Regression")
    mlflow.log_param("dataset", "Iris")
    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(model, artifact_path="model")

    print("Training completed!")
    print("Accuracy:", accuracy)

print("MLflow tracking completed!")