"""
preprocess.py
-------------
Data cleaning and feature engineering for Titanic dataset.
"""

import pandas as pd
import numpy as np


def load_data(filepath: str) -> pd.DataFrame:
    """Load the Titanic CSV dataset."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and drop irrelevant columns.
    """
    df = df.copy()

    # Fill missing Age with median
    df['Age'].fillna(df['Age'].median(), inplace=True)

    # Fill missing Embarked with mode
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

    # Drop columns not useful for prediction
    df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)

    print(f"[INFO] Missing values after cleaning:\n{df.isnull().sum()}")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features and encode categorical variables.
    """
    df = df.copy()

    # Encode Sex: male=0, female=1
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

    # Encode Embarked: C=0, Q=1, S=2
    df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})

    # Family size feature
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    # Is alone feature
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

    # Age group (binning)
    df['AgeGroup'] = pd.cut(df['Age'],
                             bins=[0, 12, 18, 35, 60, 100],
                             labels=[0, 1, 2, 3, 4])
    df['AgeGroup'] = df['AgeGroup'].astype(int)

    print("[INFO] Feature engineering complete.")
    return df


def get_features_and_target(df: pd.DataFrame):
    """
    Split dataframe into feature matrix X and target vector y.
    """
    target = 'Survived'
    features = [col for col in df.columns if col != target]

    X = df[features]
    y = df[target]

    print(f"[INFO] Features: {list(X.columns)}")
    return X, y


def preprocess_pipeline(filepath: str):
    """Full preprocessing pipeline."""
    df = load_data(filepath)
    df = clean_data(df)
    df = engineer_features(df)
    X, y = get_features_and_target(df)
    return X, y


if __name__ == "__main__":
    X, y = preprocess_pipeline("../data/titanic.csv")
    print(f"\nFinal X shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
