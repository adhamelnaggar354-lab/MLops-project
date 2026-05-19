import os
import pandas as pd

# رابط الداتا الخام الكلاسيكية لـ Telco Churn
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RAW_DATA_PATH = "data/raw/customer_churn.csv"

def download_data():
    """تحميل البيانات وحفظها محلياً في الفولدر"""
    if not os.path.exists('data/raw'):
        os.makedirs('data/raw')
    
    if not os.path.exists(RAW_DATA_PATH):
        print("📥 Downloading Telco Churn Dataset...")
        df = pd.read_csv(DATA_URL)
        df.to_csv(RAW_DATA_PATH, index=False)
        print(f"✅ Data saved successfully to {RAW_DATA_PATH}")
    else:
        print("📊 Raw data file already exists.")

def validate_dataset():
    """عمل فحص وتأكيد على البيانات والـ Schema وتوزيع الـ Target"""
    if not os.path.exists(RAW_DATA_PATH):
        print("❌ Error: Raw data file not found!")
        return
    
    df = pd.read_csv(RAW_DATA_PATH)
    print("\n" + "="*40 + "\n🔎 STARTING DATA VALIDATION CHECKS\n" + "="*40)
    
    # 1. حجم البيانات
    print(f"📐 Shape of Dataset: {df.shape[0]} Rows, {df.shape[1]} Columns")
    
    # 2. فحص الـ Schema Consistency
    required_columns = ['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Contract', 'Churn']
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if len(missing_cols) == 0:
        print("✅ Schema Check: Passed! All critical columns are present.")
    else:
        print(f"❌ Schema Check: Failed! Missing columns: {missing_cols}")
    
    # 3. فحص الـ Nulls والمسافات الفاضية الخفية
    null_counts = df.isnull().sum().sum()
    empty_spaces = (df['TotalCharges'] == ' ').sum()
    print(f"🔍 Missing Values (Explicit Nulls): {null_counts}")
    if empty_spaces > 0:
        print(f"⚠️ Warning: Found {empty_spaces} hidden empty strings in 'TotalCharges' column!")

    # 4. فحص الـ Class Imbalance
    print("\n🎯 Target Label Distribution ('Churn'):")
    churn_counts = df['Churn'].value_counts()
    churn_pct = df['Churn'].value_counts(normalize=True) * 100
    for val in churn_counts.index:
        print(f"   - {val}: {churn_counts[val]} ({churn_pct[val]:.2f}%)")
        
    print("="*40 + "\n")

if __name__ == "__main__":
    download_data()
    validate_dataset()