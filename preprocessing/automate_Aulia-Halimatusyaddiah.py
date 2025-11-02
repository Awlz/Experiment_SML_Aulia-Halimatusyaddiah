import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE


def preprocess_diabetes_data(csv_path, target_col='diabetes', test_size=0.2, random_state=42, save_output=True):

    # Membaca dataset
    df = pd.read_csv(csv_path)
    print(f"Dataset awal: {df.shape}")

    # Hapus duplikat
    df = df.drop_duplicates()
    print(f"Setelah hapus duplikat: {df.shape}")

    # Encoding kolom kategorikal
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
    print(f"Encoding kolom kategorikal selesai. Kolom yang di-encode: {cat_cols}")

    # Memisahkan fitur dan target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Standarisasi fitur numerik
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    # Split data menjadi train-test
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    print("Proporsi kelas di train:", y_train.value_counts(normalize=True))
    print("Proporsi kelas di test:", y_test.value_counts(normalize=True))

    # Menangani imbalance menggunakan SMOTE
    print("Distribusi sebelum SMOTE:", np.bincount(y_train))
    smote = SMOTE(random_state=random_state)
    X_train, y_train = smote.fit_resample(X_train, y_train)
    print("Distribusi setelah SMOTE:", np.bincount(y_train))

    # Menyimpan hasil preprocessing ke file .csv
    if save_output:
        save_preprocessed_data(X_train, y_train, X_test, y_test)

    return X_train, y_train, X_test, y_test


def save_preprocessed_data(X_train, y_train, X_test, y_test, output_dir="preprocessing"):
    os.makedirs(output_dir, exist_ok=True)

    # Meyimpan masing-masing file hasil pre-processing
    X_train.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
    y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_dir, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)

    print(f"Hasil preprocessing berhasil disimpan di folder '{output_dir}/'")
    print("File yang disimpan:")
    print(" - X_train.csv")
    print(" - y_train.csv")
    print(" - X_test.csv")
    print(" - y_test.csv")

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = preprocess_diabetes_data(
        "diabetes_prediction_dataset.csv"
    )
