import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    print("Warning: imbalanced-learn not installed. Skipping SMOTE demo.")
    SMOTE = None

class UPISmoteEngine:
    """
    Addresses the 'imbalanced dataset' objective for Tracks 1 (NPCI's UPI Fraud Detection).
    Implements SMOTE (Synthetic Minority Over-sampling Technique) to better predict rare fraud cases.
    """
    def __init__(self, csv_data):
        self.df = pd.read_csv(csv_data)
        self.scaler = StandardScaler()
        self.le = LabelEncoder()

    def preprocess(self):
        print("Preprocessing transaction data for anomaly detection...")
        # Mock preprocessing for generic 'Online Payments Fraud' datasets
        # Example columns: step, type, amount, oldbalanceOrg, newbalanceOrig, isFraud
        
        # Handle categorical 'type' data
        if 'type' in self.df.columns:
            self.df['type'] = self.le.fit_transform(self.df['type'])
            
        # Select features for fraud prediction
        feature_cols = ['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig']
        X = self.df[[c for c in feature_cols if c in self.df.columns]]
        y = self.df['isFraud'] if 'isFraud' in self.df.columns else self.df['label']
        
        return X, y

    def train_with_smote(self, X, y):
        """
        Trains a model using SMOTE to handle the rare occurrence of UPI fraud (1:1000 ratio).
        Satisfies the Blue Team Objective for Track 1.
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        
        print(f"Original fraud distribution: {np.bincount(y_train)}")
        
        if SMOTE:
            print("Applying SMOTE to balance minority class (Fraud)...")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
            print(f"Post-SMOTE distribution: {np.bincount(y_resampled)}")
        else:
            X_resampled, y_resampled = X_train, y_train
            
        # Scaling
        X_resampled = self.scaler.fit_transform(X_resampled)
        X_test = self.scaler.transform(X_test)
        
        # Ensemble Method (Random Forest) as requested in Track 1 Objectives
        print("Training Ensemble Method (Random Forest) for UPI Anomaly Detection...")
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_resampled, y_resampled)
        
        y_pred = model.predict(X_test)
        print("\n--- Model Evaluation (Track 1) ---")
        print(classification_report(y_test, y_pred))
        
        return model

if __name__ == "__main__":
    # In a real run, this would load the 'Online payment fraud' dataset from Kaggle
    # For now, we provide the architecture to be demoed in the proposal.
    print("UPI Anomaly Search Engine initialized for NPCI Blue Team Track 1.")
    # engine = UPISmoteEngine("fraud_dataset.csv")
    # X, y = engine.preprocess()
    # engine.train_with_smote(X, y)
