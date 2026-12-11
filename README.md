# Basic ML Project: Iris Flower Classification

A beginner-friendly Machine Learning project using Python and `scikit-learn`.

## Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

## Run

```bash
python iris_ml.py
```

## What It Does
1. Loads the built-in Iris dataset into a `pandas` DataFrame.
2. Splits the data into features (`X`) and target (`y`), then into 80% training and 20% testing sets.
3. Trains a `RandomForestClassifier` model.
4. Evaluates accuracy and prints a classification report on the test set.
5. Predicts the species of a new flower sample.
