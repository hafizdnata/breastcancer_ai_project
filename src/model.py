import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ========================
# LOAD DATA
# ========================
def load_data(path):
    df = pd.read_csv(path, header=None)
    return df


# ========================
# PREPROCESSING
# ========================
def preprocess(df):
    # hapus ID
    df = df.drop(0, axis=1)

    # encode label
    df[1] = df[1].map({'M': 1, 'B': 0})

    # pisahkan fitur & label
    X = df.drop(1, axis=1)
    y = df[1]

    return X, y


# ========================
# TRAIN MODEL
# ========================
def train_svm(X_train, y_train):
    model = SVC(kernel='rbf')
    model.fit(X_train, y_train)
    return model


# ========================
# EVALUASI
# ========================
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return acc, cm, report


# ========================
# MAIN PIPELINE
# ========================
def run_pipeline(path="data/wdbc.data"):
    # load
    df = load_data(path)

    # preprocess
    X, y = preprocess(df)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # train
    model = train_svm(X_train, y_train)

    # evaluate
    acc, cm, report = evaluate(model, X_test, y_test)

    print("Akurasi:", acc)
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)


# ========================
# RUN
# ========================
if __name__ == "__main__":
    run_pipeline()
