import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor - Demo",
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
    .demo-notice {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2196f3;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Demo prediction function (simulated)
def predict_attrition_demo(employee_data):
    """Demo prediction function using rule-based logic"""
    
    # Risk factors (simplified rules)
    risk_score = 0.0
    
    # High risk factors
    if employee_data['OverTime'] == 'Yes':
        risk_score += 0.3
    if employee_data['JobSatisfaction'] <= 2:
        risk_score += 0.25
    if employee_data['WorkLifeBalance'] <= 2:
        risk_score += 0.2
    if employee_data['EnvironmentSatisfaction'] <= 2:
        risk_score += 0.15
    if employee_data['YearsAtCompany'] <= 2:
        risk_score += 0.1
    if employee_data['MaritalStatus'] == 'Single':
        risk_score += 0.05
    if employee_data['Department'] == 'Sales':
        risk_score += 0.05
    
    # Income factor
    if employee_data['MonthlyIncome'] < 5000:
        risk_score += 0.1
    
    # Age factor
    if employee_data['Age'] < 30:
        risk_score += 0.05
    
    # Ensure probability is between 0 and 1
    probability = min(max(risk_score, 0.1), 0.9)
    
    pred = int(probability > 0.5)
    
    return {
        "probability": probability,
        "prediction": pred,
        "prediction_text": "Likely to Leave" if pred == 1 else "Likely to Stay",
        "risk_level": "High" if probability > 0.7 else "Medium" if probability > 0.3 else "Low"
    }

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">👥 Employee Attrition Predictor</h1>', unsafe_allow_html=True)
    st.markdown("### Predict employee attrition risk using machine learning")
    
    # Demo notice
    st.markdown("""
    <div class="demo-notice">
        <h4>🎯 Demo Mode</h4>
        <p>This is a demo version using rule-based predictions. To use the full machine learning model:</p>
        <ol>
            <li>Download the IBM HR dataset from Kaggle</li>
            <li>Run the Jupyter notebook to train the models</li>
            <li>Use the full version of this app</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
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
        result = predict_attrition_demo(employee_data)
        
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
        
        # Feature importance visualization (demo)
        st.markdown("### 🔍 Key Risk Factors")
        
        # Create risk factors DataFrame
        risk_factors = []
        if employee_data['OverTime'] == 'Yes':
            risk_factors.append({'Factor': 'OverTime', 'Impact': 'High', 'Value': 'Yes'})
        if employee_data['JobSatisfaction'] <= 2:
            risk_factors.append({'Factor': 'Job Satisfaction', 'Impact': 'High', 'Value': f'{employee_data["JobSatisfaction"]}/4'})
        if employee_data['WorkLifeBalance'] <= 2:
            risk_factors.append({'Factor': 'Work-Life Balance', 'Impact': 'High', 'Value': f'{employee_data["WorkLifeBalance"]}/4'})
        if employee_data['EnvironmentSatisfaction'] <= 2:
            risk_factors.append({'Factor': 'Environment Satisfaction', 'Impact': 'Medium', 'Value': f'{employee_data["EnvironmentSatisfaction"]}/4'})
        if employee_data['YearsAtCompany'] <= 2:
            risk_factors.append({'Factor': 'Years at Company', 'Impact': 'Medium', 'Value': f'{employee_data["YearsAtCompany"]} years'})
        if employee_data['MaritalStatus'] == 'Single':
            risk_factors.append({'Factor': 'Marital Status', 'Impact': 'Low', 'Value': 'Single'})
        if employee_data['Department'] == 'Sales':
            risk_factors.append({'Factor': 'Department', 'Impact': 'Low', 'Value': 'Sales'})
        
        if risk_factors:
            risk_df = pd.DataFrame(risk_factors)
            
            # Create horizontal bar chart
            fig_importance = px.bar(
                risk_df,
                x='Impact',
                y='Factor',
                orientation='h',
                title='Identified Risk Factors',
                color='Impact',
                color_discrete_map={'High': '#f44336', 'Medium': '#ff9800', 'Low': '#ffc107'},
                text='Value'
            )
            fig_importance.update_layout(height=400)
            st.plotly_chart(fig_importance, use_container_width=True)
        else:
            st.info("✅ No major risk factors identified for this employee profile.")
    
    # Information section
    with st.expander("ℹ️ About This Demo"):
        st.markdown("""
        ### Employee Attrition Predictor - Demo Version
        
        This demo version uses rule-based logic to predict employee attrition risk based on key factors:
        
        **High Impact Factors:**
        - OverTime (Yes = +30% risk)
        - Job Satisfaction (≤2 = +25% risk)
        - Work-Life Balance (≤2 = +20% risk)
        
        **Medium Impact Factors:**
        - Environment Satisfaction (≤2 = +15% risk)
        - Years at Company (≤2 = +10% risk)
        - Monthly Income (<5000 = +10% risk)
        
        **Low Impact Factors:**
        - Marital Status (Single = +5% risk)
        - Department (Sales = +5% risk)
        - Age (<30 = +5% risk)
        
        ### To Use the Full ML Model:
        
        1. **Download Dataset**: Get the IBM HR dataset from Kaggle
        2. **Run Notebook**: Execute `employee_attrition_predictor.ipynb`
        3. **Launch Full App**: Use `app_streamlit.py` with trained models
        
        ### Key Insights from Research:
        
        - **OverTime** is the strongest predictor of attrition
        - **Job Satisfaction** and **Work-Life Balance** are critical factors
        - **New employees** (0-2 years) are at higher risk
        - **Sales department** typically has higher attrition rates
        
        ### Business Impact:
        
        - Early identification of at-risk employees
        - Proactive retention strategies
        - Data-driven HR decision making
        - Cost savings from reduced turnover
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>Employee Attrition Predictor - Demo Version | Built with Streamlit</p>
        <p>For HR Analytics and Employee Retention Strategies</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
