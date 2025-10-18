#!/usr/bin/env python3
"""
Employee Attrition Prediction - Complete Pipeline Runner
This script runs the complete ML pipeline and then launches the Streamlit app.
"""

import os
import sys
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import xgboost as xgb

# Statistical Analysis
from scipy.stats import chi2_contingency, ttest_ind

# Imbalanced Data Handling
from imblearn.over_sampling import SMOTE

# Model Persistence
import joblib

def main():
    print("EMPLOYEE ATTRITION PREDICTION - COMPLETE PIPELINE")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found: {dataset_path}")
        print("Please download the IBM HR dataset from Kaggle and place it in the project directory.")
        return
    
    print(f"SUCCESS: Dataset found: {dataset_path}")
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    df = pd.read_csv(dataset_path)
    print(f"Dataset shape: {df.shape}")
    
    # Convert Attrition to binary
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
    print(f"Attrition rate: {df['Attrition'].mean():.2%}")
    
    # Remove constant columns
    constant_columns = []
    for col in df.columns:
        if df[col].nunique() == 1:
            constant_columns.append(col)
    
    if constant_columns:
        print(f"Removing constant columns: {constant_columns}")
        df = df.drop(columns=constant_columns)
    
    # Separate features and target
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    
    # Identify categorical and numerical columns
    categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
    numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"Categorical columns: {len(categorical_columns)}")
    print(f"Numerical columns: {len(numerical_columns)}")
    
    # Encode categorical variables
    print("\n🔄 Encoding categorical variables...")
    X_encoded = X.copy()
    label_encoders = {}
    
    for col in categorical_columns:
        if X[col].nunique() == 2:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col])
            label_encoders[col] = le
            print(f"  • {col}: Label encoded")
    
    # One-hot encode multi-category variables
    multi_cat_columns = [col for col in categorical_columns if X[col].nunique() > 2]
    if multi_cat_columns:
        X_encoded = pd.get_dummies(X_encoded, columns=multi_cat_columns, prefix=multi_cat_columns)
        print(f"  • Multi-category columns: {multi_cat_columns}")
    
    # Scale numerical features
    print("\n📏 Scaling numerical features...")
    scaler = StandardScaler()
    X_scaled = X_encoded.copy()
    
    numerical_cols_to_scale = [col for col in numerical_columns if col in X_scaled.columns]
    if numerical_cols_to_scale:
        X_scaled[numerical_cols_to_scale] = scaler.fit_transform(X_scaled[numerical_cols_to_scale])
        print(f"Scaled {len(numerical_cols_to_scale)} numerical columns")
    
    # Split the data
    print("\n✂️ Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Handle class imbalance
    print("\n⚖️ Handling class imbalance with SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    # Train models
    print("\n🤖 Training models...")
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    }
    
    results = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train_balanced, y_train_balanced)
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        trained_models[name] = model
        print(f"    ROC-AUC: {results[name]['ROC-AUC']:.3f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['ROC-AUC'])
    best_model = trained_models[best_model_name]
    
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   ROC-AUC: {results[best_model_name]['ROC-AUC']:.3f}")
    print(f"   F1-Score: {results[best_model_name]['F1-Score']:.3f}")
    
    # Save models
    print("\n💾 Saving models...")
    os.makedirs('models', exist_ok=True)
    
    model_path = './models/employee_attrition_model.joblib'
    joblib.dump(best_model, model_path)
    print(f"✅ Model saved: {model_path}")
    
    preprocessing_path = './models/preprocessing_objects.joblib'
    preprocessing_objects = {
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': X_scaled.columns.tolist(),
        'categorical_columns': categorical_columns,
        'numerical_columns': numerical_columns
    }
    joblib.dump(preprocessing_objects, preprocessing_path)
    print(f"✅ Preprocessing objects saved: {preprocessing_path}")
    
    # Test prediction function
    print("\n🧪 Testing prediction function...")
    
    def predict_attrition(sample_dict):
        try:
            df_sample = pd.DataFrame([sample_dict])
            df_processed_sample = df_sample.copy()
            
            # Remove constant columns
            for col in constant_columns:
                if col in df_processed_sample.columns:
                    df_processed_sample = df_processed_sample.drop(columns=[col])
            
            # Encode categorical variables
            for col in categorical_columns:
                if col in df_processed_sample.columns:
                    if col in label_encoders:
                        df_processed_sample[col] = label_encoders[col].transform(df_processed_sample[col])
                    else:
                        df_processed_sample = pd.get_dummies(df_processed_sample, columns=[col], prefix=[col])
            
            # Ensure all features are present
            for feature in X_scaled.columns:
                if feature not in df_processed_sample.columns:
                    df_processed_sample[feature] = 0
            
            df_processed_sample = df_processed_sample[X_scaled.columns]
            
            # Scale numerical features
            numerical_cols_to_scale = [col for col in numerical_columns if col in df_processed_sample.columns]
            if numerical_cols_to_scale:
                df_processed_sample[numerical_cols_to_scale] = scaler.transform(df_processed_sample[numerical_cols_to_scale])
            
            prob = best_model.predict_proba(df_processed_sample)[0, 1]
            pred = int(prob > 0.5)
            
            return {
                "probability": prob,
                "prediction": pred,
                "prediction_text": "Likely to Leave" if pred == 1 else "Likely to Stay",
                "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"
            }
        except Exception as e:
            return {"error": f"Prediction failed: {str(e)}"}
    
    # Test with sample data
    sample_employee = {
        "Age": 29, "BusinessTravel": "Travel_Rarely", "DailyRate": 1100,
        "Department": "Sales", "DistanceFromHome": 1, "Education": 3,
        "EducationField": "Life Sciences", "EnvironmentSatisfaction": 2,
        "Gender": "Male", "HourlyRate": 50, "JobInvolvement": 3,
        "JobLevel": 1, "JobRole": "Sales Executive", "JobSatisfaction": 2,
        "MaritalStatus": "Single", "MonthlyIncome": 4000, "MonthlyRate": 20000,
        "NumCompaniesWorked": 2, "OverTime": "Yes", "PercentSalaryHike": 11,
        "PerformanceRating": 3, "RelationshipSatisfaction": 2,
        "StockOptionLevel": 0, "TotalWorkingYears": 6, "TrainingTimesLastYear": 2,
        "WorkLifeBalance": 2, "YearsAtCompany": 4, "YearsInCurrentRole": 2,
        "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2
    }
    
    result = predict_attrition(sample_employee)
    if "error" not in result:
        print(f"✅ Sample prediction successful!")
        print(f"   Probability: {result['probability']:.3f}")
        print(f"   Prediction: {result['prediction_text']}")
        print(f"   Risk Level: {result['risk_level']}")
    else:
        print(f"❌ Sample prediction failed: {result['error']}")
    
    print("\n🎉 Pipeline completed successfully!")
    print("\n📊 Model Performance Summary:")
    for name, metrics in results.items():
        print(f"  {name}:")
        print(f"    ROC-AUC: {metrics['ROC-AUC']:.3f}")
        print(f"    F1-Score: {metrics['F1-Score']:.3f}")
    
    print(f"\n🚀 Launching Streamlit app...")
    print("The app will open in your browser at http://localhost:8501")
    
    # Launch Streamlit app
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app_streamlit.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to launch Streamlit app: {e}")
        print("You can manually run: streamlit run app_streamlit.py")

if __name__ == "__main__":
    main()
