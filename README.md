# Employee Attrition Prediction - Complete HR Analytics Pipeline

## 🎯 Project Overview

This project builds a comprehensive end-to-end HR analytics and attrition prediction pipeline using the IBM HR Employee Attrition dataset from Kaggle. It performs data exploration, statistical analysis, machine learning modeling, and provides actionable HR insights.

### Goal
Predict whether an employee is likely to leave (Attrition = "Yes") or stay ("No") based on satisfaction, income, tenure, and performance-related features.

## 📁 Project Structure

```
Moni_sml/
├── employee_attrition_predictor.ipynb    # Main Jupyter notebook
├── app_streamlit.py                      # Streamlit web application
├── requirements.txt                       # Python dependencies
├── README.md                             # This file
├── models/                               # Saved models (created after running notebook)
│   ├── employee_attrition_model.joblib
│   └── preprocessing_objects.joblib
└── WA_Fn-UseC_-HR-Employee-Attrition.csv # Dataset (download from Kaggle)
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
Download the IBM HR Employee Attrition dataset from Kaggle:
- [Kaggle Dataset Link](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-employee-attrition-performance)
- Save as `WA_Fn-UseC_-HR-Employee-Attrition.csv` in the project root

### 3. Run the Analysis
```bash
jupyter notebook employee_attrition_predictor.ipynb
```

### 4. Launch Web Application (Optional)
```bash
streamlit run app_streamlit.py
```

## 📊 Dataset Information

**Source**: IBM HR Analytics Employee Attrition & Performance Dataset (Kaggle)

**Features**:
- **Personal**: Age, Gender, MaritalStatus, Education, EducationField
- **Job**: Department, JobRole, JobLevel, JobSatisfaction, JobInvolvement
- **Compensation**: MonthlyIncome, PercentSalaryHike, StockOptionLevel
- **Experience**: YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion
- **Work Environment**: WorkLifeBalance, EnvironmentSatisfaction, OverTime
- **Other**: BusinessTravel, DistanceFromHome, TrainingTimesLastYear

## 🔍 Analysis Pipeline

### 1. Data Loading & Inspection
- Load and explore the dataset
- Check for missing values and data types
- Convert target variable to binary format

### 2. Exploratory Data Analysis (EDA)
- Age and income distributions
- Attrition rates by department, gender, marital status
- Satisfaction metrics analysis
- Correlation heatmap for numerical features

### 3. Statistical Analysis
- Chi-square tests for categorical variables
- T-tests for continuous variables
- Identification of significant predictors

### 4. Data Preprocessing
- Categorical variable encoding (LabelEncoder, OneHotEncoder)
- Numerical feature scaling (StandardScaler)
- Train/test split (80/20)
- SMOTE for handling class imbalance

### 5. Machine Learning Modeling
- **Logistic Regression**: Baseline model with interpretable coefficients
- **Random Forest**: Ensemble method with feature importance
- **XGBoost**: Gradient boosting with high performance

### 6. Model Evaluation
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC analysis
- Confusion matrix visualization
- Cross-validation scores

### 7. Feature Importance & Explainability
- Model-specific feature importance
- SHAP analysis (if available)
- Permutation importance
- Top predictors identification

### 8. Model Deployment
- Save trained model and preprocessing objects
- Create prediction helper function
- Streamlit web application for interactive predictions

## 🎯 Key Findings

### Top Factors Influencing Attrition:
1. **OverTime** - Employees working overtime have significantly higher attrition rates
2. **Job Satisfaction** - Lower job satisfaction strongly correlates with leaving
3. **Work-Life Balance** - Poor work-life balance is a major retention risk
4. **Environment Satisfaction** - Workplace environment significantly impacts retention
5. **Years at Company** - Newer employees (0-2 years) are more likely to leave
6. **Monthly Income** - Lower income levels correlate with higher attrition
7. **Marital Status** - Single employees have higher attrition rates
8. **Department** - Sales department shows higher attrition rates

## 💡 HR Strategy Recommendations

### Immediate Actions:
1. **Reduce Overtime Dependency**
   - Implement better workload distribution
   - Hire additional staff to reduce overtime needs
   - Offer flexible working hours

2. **Improve Job Satisfaction**
   - Conduct regular employee satisfaction surveys
   - Implement recognition and reward programs
   - Provide clear career advancement paths

3. **Enhance Work-Life Balance**
   - Offer remote work options
   - Implement flexible scheduling
   - Provide wellness programs

4. **Focus on New Employees**
   - Strengthen onboarding programs
   - Assign mentors to new hires
   - Provide early career development opportunities

## 🌐 Web Application Features

The Streamlit application provides:

- **Interactive Form**: Easy input of employee information
- **Real-time Prediction**: Instant attrition risk assessment
- **Risk Visualization**: Gauge charts and progress bars
- **Actionable Recommendations**: HR strategies based on risk level
- **Feature Importance**: Understanding of key predictors

## 📈 Model Performance

Expected performance metrics:
- **Accuracy**: >85%
- **Precision**: >80%
- **Recall**: >75%
- **ROC-AUC**: >0.85

## 🔧 Technical Requirements

### Python Packages:
- pandas, numpy, matplotlib, seaborn
- scikit-learn, xgboost
- statsmodels, scipy
- imbalanced-learn, joblib
- streamlit, plotly
- shap (optional)

### System Requirements:
- Python 3.8+
- 4GB RAM minimum
- 1GB disk space

## 🚀 Usage Examples

### Jupyter Notebook
```python
# Run all cells in sequence
# The notebook will automatically:
# 1. Load and explore data
# 2. Perform statistical analysis
# 3. Train multiple models
# 4. Evaluate performance
# 5. Save the best model
```

### Streamlit App
```bash
streamlit run app_streamlit.py
# Open browser to http://localhost:8501
# Fill out employee information form
# Get instant attrition risk prediction
```

### Python Script
```python
import joblib

# Load model and preprocessing
model = joblib.load('./models/employee_attrition_model.joblib')
preprocessing = joblib.load('./models/preprocessing_objects.joblib')

# Make prediction
employee_data = {
    "Age": 29,
    "OverTime": "Yes",
    "JobSatisfaction": 2,
    "MonthlyIncome": 4000,
    # ... other features
}

result = predict_attrition(employee_data)
print(f"Attrition Probability: {result['probability']:.1%}")
```

## 📊 Business Impact

### Expected Benefits:
- **20% reduction** in attrition rate within 6 months
- **15% improvement** in employee satisfaction
- **Cost savings** from reduced turnover
- **Proactive retention** strategies

### Success Metrics:
- Model accuracy and performance
- Attrition rate reduction
- Employee satisfaction scores
- Retention cost savings
- Early intervention success rate

## 🔄 Continuous Improvement

1. **Monthly Updates**: Retrain model with new data
2. **Quarterly Reviews**: Assess strategy effectiveness
3. **Annual Analysis**: Comprehensive model rebuild

## 📚 Additional Resources

- [Kaggle Dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-employee-attrition-performance)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [SHAP Documentation](https://shap.readthedocs.io/)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- IBM for providing the HR dataset
- Kaggle community for data science resources
- Open source contributors for the amazing libraries used

---

**Built with ❤️ for HR Analytics and Employee Retention**
