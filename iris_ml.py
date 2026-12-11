"""
Basic Machine Learning Project: Iris Flower Classification
Goal: Predict the species of an Iris flower from its sepal and petal measurements.
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def main():
    # 1. Load the dataset
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target

    print("=== First 5 rows of the dataset ===")
    print(df.head(), "\n")

    # 2. Split into features (X) and target (y)
    X = df.drop("species", axis=1)
    y = df["species"]

    # 3. Split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Choose and train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. Evaluate on unseen test data
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    # 6. Make a prediction on a new flower sample
    sample = [[5.1, 3.5, 1.4, 0.2]]
    predicted_class = model.predict(sample)[0]
    print(f"Sample {sample[0]} predicted as: {iris.target_names[predicted_class]}")


if __name__ == "__main__":
    main()
