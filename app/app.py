import streamlit as st
import pandas as pd
from inference import CreditScorePredictor
import os

st.set_page_config(page_title="Credit Score Predictor", layout="wide")

st.title("💳 Credit Score Classification App")
st.write("Predict whether a customer's credit score is **Poor**, **Standard**, or **Good** based on their financial history and behavior.")

@st.cache_resource
def load_predictor():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, '../models/credit_score_model_artifacts.pkl')
    if os.path.exists(model_path):
        return CreditScorePredictor()
    return None

predictor = load_predictor()

if not predictor:
    st.error("⚠️ Model artifacts not found. Please run the training script (`ml_creditscore_classification.py`) first to generate 'credit_score_model_artifacts.pkl'.")
    st.stop()

# Create a form for user input
with st.form("prediction_form"):
    st.subheader("👤 Customer Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        annual_income = st.number_input("Annual Income ($)", min_value=0.0, value=50000.0)
        monthly_inhand_salary = st.number_input("Monthly Inhand Salary ($)", min_value=0.0, value=4000.0)
        num_bank_accounts = st.number_input("Num Bank Accounts", min_value=0, max_value=20, value=2)
        num_credit_card = st.number_input("Num Credit Cards", min_value=0, max_value=20, value=2)
        interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=10.0)
        
    with col2:
        num_of_loan = st.number_input("Num of Loans", min_value=0, max_value=50, value=1)
        delay_from_due_date = st.number_input("Delay from Due Date (days)", min_value=0, value=5)
        num_of_delayed_payment = st.number_input("Num of Delayed Payments", min_value=0, value=2)
        changed_credit_limit = st.number_input("Changed Credit Limit", value=5.0)
        num_credit_inquiries = st.number_input("Num Credit Inquiries", min_value=0, value=1)
        outstanding_debt = st.number_input("Outstanding Debt ($)", min_value=0.0, value=1000.0)
        
    with col3:
        credit_utilization_ratio = st.number_input("Credit Utilization Ratio (%)", min_value=0.0, max_value=100.0, value=30.0)
        total_emi_per_month = st.number_input("Total EMI per Month ($)", min_value=0.0, value=200.0)
        amount_invested_monthly = st.number_input("Amount Invested Monthly ($)", min_value=0.0, value=100.0)
        monthly_balance = st.number_input("Monthly Balance ($)", value=300.0)
        
        st.write("Credit History Age")
        hist_col1, hist_col2 = st.columns(2)
        with hist_col1:
            ch_years = st.number_input("Years", min_value=0, max_value=50, value=10)
        with hist_col2:
            ch_months = st.number_input("Months", min_value=0, max_value=11, value=5)
        credit_history_age = f"{ch_years} Years and {ch_months} Months"
        
    st.subheader("📋 Categorical Information")
    col4, col5 = st.columns(2)
    
    with col4:
        occupation = st.selectbox("Occupation", ['Scientist', 'Teacher', 'Engineer', 'Entrepreneur', 'Developer', 'Lawyer', 'Media_Manager', 'Doctor', 'Journalist', 'Manager', 'Accountant', 'Musician', 'Mechanic', 'Writer', 'Architect'])
        type_of_loan = st.text_input("Type of Loan", value="Auto Loan, Personal Loan")
        credit_mix = st.selectbox("Credit Mix", ["Bad", "Standard", "Good"])
        
    with col5:
        payment_of_min_amount = st.selectbox("Payment of Min Amount", ["Yes", "No", "NM"])
        payment_behaviour = st.selectbox("Payment Behaviour", ["High_spent_Small_value_payments", "Low_spent_Large_value_payments", "Low_spent_Medium_value_payments", "Low_spent_Small_value_payments", "High_spent_Medium_value_payments", "High_spent_Large_value_payments"])
        
    st.markdown("---")
    risk_averse = st.checkbox("🛡️ Apply Risk-Averse Logic (Strictly flag Poor credit for risk mitigation)", value=True)
    submitted = st.form_submit_button("Predict Credit Score 🚀")

if submitted:
    # Build dictionary
    input_data = {
        'Age': age,
        'Annual_Income': annual_income,
        'Monthly_Inhand_Salary': monthly_inhand_salary,
        'Num_Bank_Accounts': num_bank_accounts,
        'Num_Credit_Card': num_credit_card,
        'Interest_Rate': interest_rate,
        'Num_of_Loan': num_of_loan,
        'Delay_from_due_date': delay_from_due_date,
        'Num_of_Delayed_Payment': num_of_delayed_payment,
        'Changed_Credit_Limit': changed_credit_limit,
        'Num_Credit_Inquiries': num_credit_inquiries,
        'Outstanding_Debt': outstanding_debt,
        'Credit_Utilization_Ratio': credit_utilization_ratio,
        'Total_EMI_per_month': total_emi_per_month,
        'Amount_invested_monthly': amount_invested_monthly,
        'Monthly_Balance': monthly_balance,
        'Credit_History_Age': credit_history_age,
        'Occupation': occupation,
        'Type_of_Loan': type_of_loan,
        'Credit_Mix': credit_mix,
        'Payment_of_Min_Amount': payment_of_min_amount,
        'Payment_Behaviour': payment_behaviour
    }
    
    with st.spinner("Analyzing profile..."):
        try:
            result = predictor.predict(input_data, risk_averse=risk_averse)
            
            st.divider()
            st.subheader("🎯 Prediction Result")
            
            predicted_class = result['predicted_class']
            
            if predicted_class == 'Good':
                st.success(f"### Predicted Credit Score: **{predicted_class}** 🌟")
            elif predicted_class == 'Standard':
                st.info(f"### Predicted Credit Score: **{predicted_class}** 👍")
            else:
                st.error(f"### Predicted Credit Score: **{predicted_class}** ⚠️")
                
            st.write("#### Probabilities breakdown:")
            probs = result['probabilities']
            
            # Display as a chart
            prob_df = pd.DataFrame({
                'Class': ['Poor', 'Standard', 'Good'],
                'Probability': [probs['Poor'], probs['Standard'], probs['Good']]
            })
            st.bar_chart(prob_df.set_index('Class'))
            
            # Check if risk averse logic overrode the raw argmax
            highest_prob_class = max(probs, key=probs.get)
            if result['risk_averse_applied'] and predicted_class != highest_prob_class:
                st.warning(f"**Note:** The raw model favored '{highest_prob_class}', but the strict **Risk-Averse threshold** flagged this profile as '{predicted_class}' to mitigate financial risk.")
                
            st.divider()
            with st.expander("🔍 Apa yang membuat AI memutuskan ini? (Model Explainability)"):
                st.write("Grafik di bawah ini menunjukkan **Top 7 Faktor** (secara global) yang paling diperhatikan oleh model AI saat menilai skor kredit nasabah:")
                
                importances_df = predictor.get_feature_importances(top_n=7)
                if importances_df is not None:
                    import matplotlib.pyplot as plt
                    import seaborn as sns
                    
                    fig, ax = plt.subplots(figsize=(8, 4))
                    sns.barplot(data=importances_df, x='Importance', y='Feature', ax=ax, hue='Feature', palette='viridis', legend=False)
                    ax.set_title('Top 7 Faktor Paling Berpengaruh', fontweight='bold')
                    ax.set_xlabel('Tingkat Kepentingan (Importance Score)')
                    ax.set_ylabel('')
                    st.pyplot(fig)
                    st.caption("Semakin panjang bar-nya, semakin krusial faktor tersebut di mata algoritma Machine Learning.")
                else:
                    st.info("Visualisasi fitur belum didukung untuk arsitektur model ini.")
                    
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
