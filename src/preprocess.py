import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

RAW_DATA_PATH = "data/raw/customer_churn.csv"
PROCESSED_DIR = "data/processed"

def preprocess_data():
    if not os.path.exists(RAW_DATA_PATH):
        print("❌ Raw data not found. Run data_validation.py first.")
        return

    print("⚙️ Starting Data Preprocessing...")
    df = pd.read_csv(RAW_DATA_PATH)

    # 1. تنظيف عمود TotalCharges من المسافات الفاضية وتحويله لأرقام
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
    # تعبئة القيم المفقودة بالـ median (المتوسط الحسابي الآمن)
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 2. حذف الـ customerID لأنه مجرد ID ملوش لازمة في التدريب
    df = df.drop(columns=['customerID'])

    # 3. تحويل الـ Categorical features لأرقام (Label Encoding / Binary)
    # تحويل الـ Target (Churn) أولاً لـ 0 و 1
    df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})

    # تحويل باقي الأعمدة النصية
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = le.fit_transform(df[col])

    # 4. فصل الـ Features عن الـ Target
    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # 5. عمل الـ Split (Train / Test) بنسبة 80% لـ 20% مع الحفاظ على التوزيع (stratify) بسبب الـ Imbalance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. عمل Feature Scaling للأعمدة الرقمية الأساسية
    scaler = StandardScaler()
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    # 7. حفظ البيانات الجاهزة في فولدر processed للـ Baseline Model
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)

    X_train.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
    y_train.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)

    print("✅ Preprocessing completed!")
    print(f"📊 Train set size: {X_train.shape[0]} | Test set size: {X_test.shape[0]}")

if __name__ == "__main__":
    preprocess_data()