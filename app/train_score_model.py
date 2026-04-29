import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


DATA_PATH="data/anime_dataset.csv"
MODEL_PATH="models/anime_score_model.pkl"


def train_model():

    df = pd.read_csv(DATA_PATH)

    # keep only rows with target
    df = df.dropna(subset=["score"])

    # clean numeric columns
    for col in [
        "episodes",
        "year",
        "members",
        "favorites"
    ]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    features = [
        "type",
        "source",
        "episodes",
        "year",
        "studios",
        "genres",
        "demographics",
        "members",
        "favorites"
    ]

    X = df[features]
    y = df["score"]

    categorical = [
        "type",
        "source",
        "studios",
        "genres",
        "demographics"
    ]

    numeric = [
        "episodes",
        "year",
        "members",
        "favorites"
    ]

    preprocessor = ColumnTransformer(
        [
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        )
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="ignore"
                        )
                    )
                ]),
                categorical
            ),
            (
                "num",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        )
                    )
                ]),
                numeric
            )
        ]
    )

    model = Pipeline([
        ("prep", preprocessor),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=50,   # reduced for speed first
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=.2,
        random_state=42
    )

    print("Training model...")
    model.fit(X_train,y_train)

    preds=model.predict(X_test)

    mae=mean_absolute_error(
        y_test,
        preds
    )

    print(f"MAE: {mae}")

    joblib.dump(
        model,
        MODEL_PATH
    )

    print("Model saved successfully")


if __name__=="__main__":
    train_model()