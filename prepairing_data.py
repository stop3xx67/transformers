import pandas as pd
from sklearn.model_selection import train_test_split


def get_data():
    df = pd.read_csv('dataset/IMDB Dataset.csv')

    df = df.rename(columns={"review": "text", "sentiment": "label"})

    df["label"] = df["label"].map({
        "positive": 1,
        "negative": 0
    })


    X = df['text'].tolist()
    y = df['label'].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
                                                    X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42,
                                                    stratify=y
                                                )

    return X_train, X_test, y_train, y_test