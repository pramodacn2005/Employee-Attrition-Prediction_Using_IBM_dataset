import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .prediction-high {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #f44336;
    }
    .prediction-low {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #4caf50;
    }
    .prediction-medium {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ff9800;
    }
</style>
""", unsafe_allow_html=True)

# Load model and preprocessing objects
@st.cache_data
def load_model_and_preprocessing():
    """Load the trained model and preprocessing objects"""
    try:
        model = joblib.load('./models/employee_attrition_model.joblib')
        preprocessing = joblib.load('./models/preprocessing_objects.joblib')
        return model, preprocessing
    except FileNotFoundError:
        st.error("Model files not found. Please run the Jupyter notebook first to train and save the model.")
        return None, None

# Prediction function
def predict_attrition_streamlit(sample_dict, model, preprocessing):
    """Predict attrition probability for a single employee"""
    try:
        # Convert to DataFrame
        df_sample = pd.DataFrame([sample_dict])
        
        # Apply preprocessing
        df_processed_sample = df_sample.copy()
        
        # Get preprocessing objects
        scaler = preprocessing['scaler']
        label_encoders = preprocessing['label_encoders']
        feature_names = preprocessing['feature_names']
        categorical_columns = preprocessing['categorical_columns']
        numerical_columns = preprocessing['numerical_columns']
        
        # Encode categorical variables
        for col in categorical_columns:
            if col in df_processed_sample.columns:
                if col in label_encoders:
                    # Binary categorical - use label encoder
                    df_processed_sample[col] = label_encoders[col].transform(df_processed_sample[col])
                else:
                    # Multi-category - use one-hot encoding
                    df_processed_sample = pd.get_dummies(df_processed_sample, columns=[col], prefix=[col])
        
        # Ensure all features are present and in correct order
        for feature in feature_names:
            if feature not in df_processed_sample.columns:
                df_processed_sample[feature] = 0
        
        # Reorder columns to match training data
        df_processed_sample = df_processed_sample[feature_names]
        
        # Scale numerical features
        numerical_cols_to_scale = [col for col in numerical_columns if col in df_processed_sample.columns]
        if numerical_cols_to_scale:
            df_processed_sample[numerical_cols_to_scale] = scaler.transform(df_processed_sample[numerical_cols_to_scale])
        
        # Make prediction
        prob = model.predict_proba(df_processed_sample)[0, 1]
        pred = int(prob > 0.5)
        
        return {
            "probability": prob,
            "prediction": pred,
            "prediction_text": "Likely to Leave" if pred == 1 else "Likely to Stay",
            "risk_level": "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"
        }
        
    except Exception as e:
        return {
            "error": f"Prediction failed: {str(e)}",
            "probability": None,
            "prediction": None
        }

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">👥 Employee Attrition Predictor</h1>', unsafe_allow_html=True)
    st.markdown("### Predict employee attrition risk using machine learning")
    
    # Load model
    model, preprocessing = load_model_and_preprocessing()
    
    if model is None or preprocessing is None:
        st.stop()
    
    # Sidebar
    st.sidebar.title("📊 Employee Information")
    st.sidebar.markdown("Enter employee details to predict attrition risk:")
    
    # Input form
    with st.sidebar.form("employee_form"):
        st.subheader("Personal Information")
        age = st.slider("Age", 18, 65, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        
        st.subheader("Job Information")
        department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
        job_role = st.selectbox("Job Role", [
            "Sales Executive", "Research Scientist", "Laboratory Technician",
            "Manufacturing Director", "Healthcare Representative", "Manager",
            "Sales Representative", "Research Director", "Human Resources"
        ])
        job_level = st.slider("Job Level", 1, 5, 2)
        education = st.slider("Education Level", 1, 5, 3)
        education_field = st.selectbox("Education Field", [
            "Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"
        ])
        
        st.subheader("Work Environment")
        job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
        work_life_balance = st.slider("Work-Life Balance", 1, 4, 3)
        environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
        relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
        job_involvement = st.slider("Job Involvement", 1, 4, 3)
        performance_rating = st.slider("Performance Rating", 1, 4, 3)
        
        st.subheader("Compensation & Benefits")
        monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
        percent_salary_hike = st.slider("Percent Salary Hike", 11, 25, 15)
        stock_option_level = st.slider("Stock Option Level", 0, 3, 1)
        
        st.subheader("Work Experience")
        total_working_years = st.slider("Total Working Years", 0, 40, 10)
        years_at_company = st.slider("Years at Company", 0, 40, 5)
        years_in_current_role = st.slider("Years in Current Role", 0, 20, 2)
        years_since_last_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
        years_with_current_manager = st.slider("Years with Current Manager", 0, 20, 2)
        num_companies_worked = st.slider("Number of Companies Worked", 0, 10, 2)
        
        st.subheader("Work Conditions")
        overtime = st.selectbox("OverTime", ["Yes", "No"])
        business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Frequently", "Travel_Rarely"])
        distance_from_home = st.slider("Distance from Home", 1, 30, 5)
        training_times_last_year = st.slider("Training Times Last Year", 0, 6, 2)
        
        # Additional fields
        daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
        hourly_rate = st.number_input("Hourly Rate", 30, 100, 50)
        monthly_rate = st.number_input("Monthly Rate", 2000, 30000, 15000)
        
        submitted = st.form_submit_button("🔮 Predict Attrition Risk")
    
    # Main content area
    if submitted:
        # Create employee data dictionary
        employee_data = {
            "Age": age,
            "BusinessTravel": business_travel,
            "DailyRate": daily_rate,
            "Department": department,
            "DistanceFromHome": distance_from_home,
            "Education": education,
            "EducationField": education_field,
            "EnvironmentSatisfaction": environment_satisfaction,
            "Gender": gender,
            "HourlyRate": hourly_rate,
            "JobInvolvement": job_involvement,
            "JobLevel": job_level,
            "JobRole": job_role,
            "JobSatisfaction": job_satisfaction,
            "MaritalStatus": marital_status,
            "MonthlyIncome": monthly_income,
            "MonthlyRate": monthly_rate,
            "NumCompaniesWorked": num_companies_worked,
            "OverTime": overtime,
            "PercentSalaryHike": percent_salary_hike,
            "PerformanceRating": performance_rating,
            "RelationshipSatisfaction": relationship_satisfaction,
            "StockOptionLevel": stock_option_level,
            "TotalWorkingYears": total_working_years,
            "TrainingTimesLastYear": training_times_last_year,
            "WorkLifeBalance": work_life_balance,
            "YearsAtCompany": years_at_company,
            "YearsInCurrentRole": years_in_current_role,
            "YearsSinceLastPromotion": years_since_last_promotion,
            "YearsWithCurrManager": years_with_current_manager
        }
        
        # Make prediction
        result = predict_attrition_streamlit(employee_data, model, preprocessing)
        
        if "error" not in result:
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Attrition Probability", f"{result['probability']:.1%}")
            
            with col2:
                st.metric("Prediction", result['prediction_text'])
            
            with col3:
                st.metric("Risk Level", result['risk_level'])
            
            # Risk level visualization
            risk_color = {
                "Low": "#4caf50",
                "Medium": "#ff9800", 
                "High": "#f44336"
            }
            
            # Progress bar for probability
            st.markdown("### 📊 Risk Assessment")
            progress_color = risk_color[result['risk_level']]
            st.markdown(f"""
            <div style="background-color: {progress_color}20; padding: 1rem; border-radius: 0.5rem; border-left: 5px solid {progress_color};">
                <h4>Attrition Risk: {result['risk_level']}</h4>
                <p>Probability: {result['probability']:.1%}</p>
                <p>Prediction: {result['prediction_text']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Risk level bar
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = result['probability'] * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Attrition Risk (%)"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': progress_color},
                    'steps': [
                        {'range': [0, 30], 'color': "#e8f5e8"},
                        {'range': [30, 70], 'color': "#fff3e0"},
                        {'range': [70, 100], 'color': "#ffebee"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Recommendations based on risk level
            st.markdown("### 💡 Recommendations")
            
            if result['risk_level'] == "High":
                st.error("🚨 **High Risk Employee** - Immediate intervention recommended")
                st.markdown("""
                **Immediate Actions:**
                - Schedule one-on-one meeting with manager
                - Review workload and overtime requirements
                - Consider salary adjustment or promotion
                - Provide additional training and development opportunities
                - Assign mentor or career coach
                """)
            elif result['risk_level'] == "Medium":
                st.warning("⚠️ **Medium Risk Employee** - Proactive measures recommended")
                st.markdown("""
                **Proactive Measures:**
                - Regular check-ins with manager
                - Monitor job satisfaction and work-life balance
                - Provide growth opportunities
                - Recognize achievements and contributions
                - Consider flexible work arrangements
                """)
            else:
                st.success("✅ **Low Risk Employee** - Continue current engagement strategies")
                st.markdown("""
                **Maintenance Strategies:**
                - Continue current engagement initiatives
                - Regular performance reviews
                - Career development planning
                - Maintain positive work environment
                - Recognize and reward good performance
                """)
            
            # Feature importance visualization (if available)
            if hasattr(model, 'feature_importances_'):
                st.markdown("### 🔍 Key Factors Influencing This Prediction")
                
                # Get feature importance
                feature_names = preprocessing['feature_names']
                importances = model.feature_importances_
                
                # Create feature importance DataFrame
                feature_importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False).head(10)
                
                # Create horizontal bar chart
                fig_importance = px.bar(
                    feature_importance_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title='Top 10 Most Important Features',
                    color='Importance',
                    color_continuous_scale='Blues'
                )
                fig_importance.update_layout(height=400)
                st.plotly_chart(fig_importance, use_container_width=True)
        
        else:
            st.error(f"❌ Prediction failed: {result['error']}")
    
    # Information section
    with st.expander("ℹ️ About This Application"):
        st.markdown("""
        ### Employee Attrition Predictor
        
        This application uses machine learning to predict employee attrition risk based on various factors including:
        
        - **Personal Information**: Age, gender, marital status
        - **Job Information**: Department, role, level, education
        - **Work Environment**: Satisfaction levels, work-life balance
        - **Compensation**: Salary, benefits, stock options
        - **Experience**: Years at company, promotions, training
        - **Work Conditions**: Overtime, travel, distance from home
        
        ### How It Works
        
        1. **Data Collection**: Enter employee information using the form
        2. **Preprocessing**: Data is encoded and scaled using the same pipeline as training
        3. **Prediction**: Machine learning model predicts attrition probability
        4. **Risk Assessment**: Results are categorized as Low, Medium, or High risk
        5. **Recommendations**: Actionable HR strategies are provided based on risk level
        
        ### Model Performance
        
        The model was trained on IBM HR Employee Attrition dataset and achieves:
        - High accuracy in predicting employee attrition
        - Identifies key risk factors
        - Provides actionable insights for HR teams
        
        ### Usage Tips
        
        - Fill out all fields accurately for best predictions
        - Use realistic values based on your organization
        - Review recommendations and take appropriate actions
        - Monitor employee satisfaction regularly
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>Employee Attrition Predictor | Built with Streamlit & Machine Learning</p>
        <p>For HR Analytics and Employee Retention Strategies</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
