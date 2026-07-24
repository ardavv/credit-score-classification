import joblib
import pandas as pd
import numpy as np
import re
import os
import sys
from sklearn.base import BaseEstimator, TransformerMixin

# Define the custom transformer exactly as it was during training
class CreditScoreDataWrangler(BaseEstimator, TransformerMixin):
    def __init__(self, num_cols, cat_cols, drop_first=False, drop_vif_features=False):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.drop_first = drop_first
        self.drop_vif_features = drop_vif_features
        self.global_medians_ = {}
        self.global_modes_ = {}
        self.capping_bounds_ = {}
        self.trained_columns_ = None
        
    def fit(self, X, y=None):
        X_fit = X.copy()
        cols = self.num_cols + self.cat_cols
        X_fit[cols] = X_fit.groupby('Customer_ID')[cols].ffill()
        self.global_medians_ = X_fit[self.num_cols].median()
        self.global_modes_ = X_fit[self.cat_cols].mode().iloc[0]
        X_fit[self.num_cols] = X_fit[self.num_cols].fillna(self.global_medians_)
        X_fit[self.cat_cols] = X_fit[self.cat_cols].fillna(self.global_modes_)
        X_fit = self._engineer_features(X_fit)
        for col in self.num_cols:
            self.capping_bounds_[col] = (X_fit[col].quantile(0.01), X_fit[col].quantile(0.99))
        cat_to_encode = ['Occupation', 'Credit_Mix', 'Payment_of_Min_Amount']
        X_fit = pd.get_dummies(X_fit, columns=[c for c in cat_to_encode if c in X_fit.columns], drop_first=self.drop_first, dtype=int)
        drop_for_model = ['Customer_ID', 'Month', 'Month_Num']
        X_fit = X_fit.drop(columns=[c for c in drop_for_model if c in X_fit.columns], errors='ignore')
        if self.drop_vif_features:
            vif_drops = ['Credit_Mix_Good', 'Credit_Mix_Standard', 'Num_of_Loan']
            X_fit = X_fit.drop(columns=[c for c in vif_drops if c in X_fit.columns], errors='ignore')
        self.trained_columns_ = X_fit.columns.tolist()
        return self
        
    def transform(self, X):
        X_trans = X.copy()
        cols = self.num_cols + self.cat_cols
        if 'Customer_ID' in X_trans.columns:
            X_trans[cols] = X_trans.groupby('Customer_ID')[cols].ffill()
        X_trans[self.num_cols] = X_trans[self.num_cols].fillna(self.global_medians_)
        X_trans[self.cat_cols] = X_trans[self.cat_cols].fillna(self.global_modes_)
        X_trans = self._engineer_features(X_trans)
        for col in self.num_cols:
            if col in self.capping_bounds_:
                lower, upper = self.capping_bounds_[col]
                X_trans[col] = np.clip(X_trans[col], lower, upper)
        cat_to_encode = ['Occupation', 'Credit_Mix', 'Payment_of_Min_Amount']
        X_trans = pd.get_dummies(X_trans, columns=[c for c in cat_to_encode if c in X_trans.columns], drop_first=self.drop_first, dtype=int)
        drop_for_model = ['Customer_ID', 'Month', 'Month_Num']
        X_trans = X_trans.drop(columns=[c for c in drop_for_model if c in X_trans.columns], errors='ignore')
        if self.drop_vif_features:
            vif_drops = ['Credit_Mix_Good', 'Credit_Mix_Standard', 'Num_of_Loan']
            X_trans = X_trans.drop(columns=[c for c in vif_drops if c in X_trans.columns], errors='ignore')
        X_trans = X_trans.reindex(columns=self.trained_columns_, fill_value=0)
        return X_trans
        
    def _engineer_features(self, df):
        if 'Payment_Behaviour' in df.columns:
            df['Payment_Behaviour'] = df['Payment_Behaviour'].replace('!@9#%8', 'Low_spent_Small_value_payments')
            spent = df['Payment_Behaviour'].str.extract(r'(High|Low)_spent')
            val = df['Payment_Behaviour'].str.extract(r'(Small|Medium|Large)_value_payments')
            df['Spent_Level'] = spent[0].map({'Low': 0, 'High': 1}).fillna(0).astype(int)
            df['Value_Payments'] = val[0].map({'Small': 1, 'Medium': 2, 'Large': 3}).fillna(1).astype(int)
            df.drop(columns=['Payment_Behaviour'], inplace=True)
            
        if 'Type_of_Loan' in df.columns:
            df['Type_of_Loan'] = df['Type_of_Loan'].astype(str).str.lower()
            loan_types = ['auto', 'home equity', 'personal', 'mortgage', 'student', 'debt consolidation', 'payday']
            for loan in loan_types:
                col_name = f"loan_{loan.replace(' ', '_')}"
                df[col_name] = df['Type_of_Loan'].str.contains(loan, na=False).astype(int)
            df.drop(columns=['Type_of_Loan'], inplace=True)
            
        return df

# ALIASING MAGIC: Tell Python that this class is also available in __main__
import __main__
__main__.CreditScoreDataWrangler = CreditScoreDataWrangler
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

    def get_feature_importances(self, top_n=10):
        """Extracts the top N global feature importances from the trained model."""
        try:
            wrangler = self.model.named_steps['wrangler']
            classifier = self.model.named_steps['classifier']
            
            # Pastikan model memiliki feature_importances_ (RF atau XGBoost)
            if hasattr(classifier, 'feature_importances_'):
                importances = classifier.feature_importances_
                features = wrangler.trained_columns_
                
                feat_imp_df = pd.DataFrame({
                    'Feature': features,
                    'Importance': importances
                })
                
                # Sort dari yang paling penting
                feat_imp_df = feat_imp_df.sort_values(by='Importance', ascending=False).head(top_n)
                return feat_imp_df
            else:
                return None
        except Exception:
            return None
