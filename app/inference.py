import joblib
import pandas as pd
import numpy as np
import re
import os

class CreditScorePredictor:
    def __init__(self, artifact_name='credit_score_model_artifacts.pkl'):
        # Memastikan path selalu relatif terhadap lokasi file inference.py ini berada
        base_dir = os.path.dirname(os.path.abspath(__file__))
        artifact_path = os.path.join(base_dir, '../models', artifact_name)
        
        artifacts = joblib.load(artifact_path)
        self.model = artifacts['model'] # This is now the full imblearn pipeline
        self.class_mapping = {0: 'Poor', 1: 'Standard', 2: 'Good'}
        
    @staticmethod
    def clean_numeric_string(x):
        if pd.isna(x): return np.nan
        if isinstance(x, (int, float)): return float(x)
        cleaned = re.sub(r'[^0-9.\-]', '', str(x))
        if cleaned == '' or cleaned == '-': return np.nan
        try:
            return float(cleaned)
        except ValueError:
            return np.nan

    @staticmethod
    def parse_credit_history(x):
        if pd.isna(x): return np.nan
        x_str = str(x)
        years, months = 0, 0
        y_match = re.search(r'(\d+)\s*Years?', x_str, re.IGNORECASE)
        m_match = re.search(r'(\d+)\s*Months?', x_str, re.IGNORECASE)
        if not y_match and not m_match: return np.nan
        if y_match: years = int(y_match.group(1))
        if m_match: months = int(m_match.group(1))
        return (years * 12) + months

    def predict(self, input_data, risk_averse=True):
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = pd.DataFrame(input_data)
            
        # 1. Clean raw string inputs for numerical columns just like before splitting
        num_cols = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 'Num_Bank_Accounts',
                    'Num_Credit_Card', 'Interest_Rate', 'Num_of_Loan', 'Delay_from_due_date',
                    'Num_of_Delayed_Payment', 'Changed_Credit_Limit', 'Num_Credit_Inquiries',
                    'Outstanding_Debt', 'Credit_Utilization_Ratio', 'Total_EMI_per_month',
                    'Amount_invested_monthly', 'Monthly_Balance', 'Credit_History_Age']
        
        for col in num_cols:
            if col in df.columns:
                if col == 'Credit_History_Age':
                    df[col] = df[col].apply(self.parse_credit_history)
                else:
                    df[col] = df[col].apply(self.clean_numeric_string)
                    
        # Dummy Customer_ID and Month for the Pipeline's DataWrangler to process (it expects them)
        if 'Customer_ID' not in df.columns:
            df['Customer_ID'] = 'CUS_INFERENCE'
        if 'Month' not in df.columns:
            df['Month'] = 'January'
        if 'Month_Num' not in df.columns:
            df['Month_Num'] = 1

        # 2. Pass to the Pipeline (handles imputation, engineering, capping, scaling, etc.)
        probs = self.model.predict_proba(df)[0]
        
        if risk_averse:
            if probs[0] > 0.35: # Custom threshold for Poor
                pred_class_idx = 0
            elif probs[1] > 0.50:
                pred_class_idx = 1
            else:
                pred_class_idx = np.argmax(probs)
        else:
            pred_class_idx = np.argmax(probs)
        
        return {
            'predicted_class': self.class_mapping[pred_class_idx],
            'probabilities': {
                'Poor': float(probs[0]),
                'Standard': float(probs[1]),
                'Good': float(probs[2])
            },
            'risk_averse_applied': risk_averse
        }
