"""
Churn Prediction Module
Machine Learning model (Random Forest) to predict customer churn
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve
)
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class ChurnPredictor:
    """Machine Learning model for customer churn prediction"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_importance = None
        self.metrics = {}
    
    def prepare_features(self, customers_df):
        """Prepare features for ML model"""
        print("\n" + "=" * 60)
        print("FEATURE ENGINEERING")
        print("=" * 60)
        
        # Create a copy
        df = customers_df.copy()
        
        # Feature engineering
        print("\n🔧 Creating features...")
        
        # 1. Tenure (days since signup)
        df['signup_date'] = pd.to_datetime(df['signup_date'])
        df['tenure_days'] = (pd.to_datetime('now') - df['signup_date']).dt.days
        
        # 2. Transaction intensity (transactions per month)
        df['transactions_per_month'] = df['total_transactions'] / (df['tenure_days'] / 30 + 1)
        
        # 3. Spending intensity (spending per month)
        df['spending_per_month'] = df['total_spent'] / (df['tenure_days'] / 30 + 1)
        
        # 4. Average order value category
        df['aov_category'] = pd.cut(
            df['avg_order_value'],
            bins=[0, 25, 50, 100, 200, float('inf')],
            labels=['Very Low', 'Low', 'Medium', 'High', 'Very High']
        )
        
        # 5. Customer engagement score
        df['engagement_score'] = (
            df['total_transactions'] * 0.3 +
            df['total_spent'] / df['total_spent'].max() * 0.4 +
            (1 - df['days_since_last_purchase'] / 365) * 0.3
        )
        
        # 6. Risk indicators
        df['is_inactive'] = (df['days_since_last_purchase'] > 60).astype(int)
        df['low_frequency'] = (df['total_transactions'] < 3).astype(int)
        df['low_spending'] = (df['total_spent'] < 50).astype(int)
        
        # 7. Time-based features
        df['days_since_last_purchase_bin'] = pd.cut(
            df['days_since_last_purchase'],
            bins=[0, 30, 60, 90, 180, 365, float('inf')],
            labels=['<30', '30-60', '60-90', '90-180', '180-365', '>365']
        )
        
        print(f"  ✅ Created {12} new features")
        
        # Select features for modeling
        feature_columns = [
            'tenure_days',
            'total_transactions',
            'total_spent',
            'avg_order_value',
            'days_since_last_purchase',
            'transactions_per_month',
            'spending_per_month',
            'engagement_score',
            'is_inactive',
            'low_frequency',
            'low_spending',
            'age'
        ]
        
        # Categorical features to encode
        categorical_columns = ['gender', 'location', 'segment', 'aov_category', 'days_since_last_purchase_bin']
        
        # Encode categorical variables
        print("\n🔄 Encoding categorical variables...")
        
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                feature_columns.append(col + '_encoded')
        
        print(f"  ✅ Total features: {len(feature_columns)}")
        
        # Prepare X and y
        X = df[feature_columns].copy()
        y = df['churned'].copy()
        
        # Handle missing values
        X = X.fillna(0)
        
        # Store customer IDs for later
        self.customer_ids = df['customer_id'].values
        self.features = feature_columns
        
        print(f"\n📊 Dataset shape: {X.shape}")
        print(f"  Churned: {y.sum()} ({y.mean()*100:.2f}%)")
        print(f"  Active: {(y==0).sum()} ({(1-y.mean())*100:.2f}%)")
        
        return X, y, feature_columns
    
    def train_model(self, X, y, test_size=0.2, random_state=42):
        """Train Random Forest model"""
        print("\n" + "=" * 60)
        print("MODEL TRAINING")
        print("=" * 60)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n📂 Data split:")
        print(f"  Training set: {len(X_train):,} samples")
        print(f"  Test set: {len(X_test):,} samples")
        
        # Scale features
        print("\n⚙️  Scaling features...")
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Initialize Random Forest
        print("\n🌲 Training Random Forest model...")
        
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_train_pred = self.model.predict(X_train_scaled)
        y_test_pred = self.model.predict(X_test_scaled)
        y_test_prob = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        # Training metrics
        train_accuracy = accuracy_score(y_train, y_train_pred)
        train_precision = precision_score(y_train, y_train_pred)
        train_recall = recall_score(y_train, y_train_pred)
        train_f1 = f1_score(y_train, y_train_pred)
        
        print("\n📊 TRAINING SET PERFORMANCE:")
        print(f"  Accuracy:  {train_accuracy*100:.2f}%")
        print(f"  Precision: {train_precision*100:.2f}%")
        print(f"  Recall:    {train_recall*100:.2f}%")
        print(f"  F1 Score:  {train_f1*100:.2f}%")
        
        # Test metrics
        test_accuracy = accuracy_score(y_test, y_test_pred)
        test_precision = precision_score(y_test, y_test_pred)
        test_recall = recall_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred)
        test_auc = roc_auc_score(y_test, y_test_prob)
        
        print("\n📊 TEST SET PERFORMANCE:")
        print(f"  Accuracy:  {test_accuracy*100:.2f}%")
        print(f"  Precision: {test_precision*100:.2f}%")
        print(f"  Recall:    {test_recall*100:.2f}%")
        print(f"  F1 Score:  {test_f1*100:.2f}%")
        print(f"  AUC-ROC:   {test_auc*100:.2f}%")
        
        # Store metrics
        self.metrics = {
            'train_accuracy': train_accuracy,
            'train_precision': train_precision,
            'train_recall': train_recall,
            'train_f1': train_f1,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'test_auc': test_auc
        }
        
        # Cross-validation
        print("\n🔄 Cross-Validation (5-fold)...")
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        print(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*2*100:.2f}%)")
        
        self.metrics['cv_accuracy_mean'] = cv_scores.mean()
        self.metrics['cv_accuracy_std'] = cv_scores.std()
        
        # Classification report
        print("\n📋 CLASSIFICATION REPORT (Test Set):")
        print(classification_report(y_test, y_test_pred, target_names=['Active', 'Churned']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_test_pred)
        print("📊 CONFUSION MATRIX:")
        print(f"  True Negatives:  {cm[0,0]:>5}  |  False Positives: {cm[0,1]:>5}")
        print(f"  False Negatives: {cm[1,0]:>5}  |  True Positives:  {cm[1,1]:>5}")
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.features,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🏆 TOP 10 MOST IMPORTANT FEATURES:")
        for i, row in self.feature_importance.head(10).iterrows():
            print(f"  {row['feature']:30s}: {row['importance']*100:.2f}%")
        
        # Save model
        self.save_model()
        
        # Generate visualizations
        self.generate_visualizations(y_test, y_test_prob, cm)
        
        return self.model, self.metrics
    
    def save_model(self):
        """Save trained model and encoders"""
        import os
        os.makedirs('models', exist_ok=True)
        
        joblib.dump(self.model, 'models/churn_model.pkl')
        joblib.dump(self.scaler, 'models/feature_scaler.pkl')
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        
        print("\n✅ Model saved to 'models/' directory")
    
    def load_model(self):
        """Load trained model"""
        self.model = joblib.load('models/churn_model.pkl')
        self.scaler = joblib.load('models/feature_scaler.pkl')
        self.label_encoders = joblib.load('models/label_encoders.pkl')
        
        print("✅ Model loaded successfully")
        
        return self.model
    
    def predict_churn(self, X):
        """Predict churn for new customers"""
        if self.model is None:
            self.load_model()
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]
        
        return predictions, probabilities
    
    def get_churn_insights(self):
        """Generate insights for churn prevention"""
        print("\n" + "=" * 60)
        print("CHURN INSIGHTS & RECOMMENDATIONS")
        print("=" * 60)
        
        insights = {
            'Key Churn Indicators': [
                "• High days since last purchase is the strongest predictor",
                "• Low transaction frequency correlates with higher churn",
                "• Lower total spending indicates higher churn risk",
                "• New customers (low tenure) have higher churn tendency"
            ],
            'At-Risk Customer Profile': [
                "• No purchase in the last 60+ days",
                "• Less than 3 total transactions",
                "• Total spending under $50",
                "• Low engagement score"
            ],
            'Prevention Strategies': [
                "1. Re-engagement Campaigns: Target customers inactive for 30+ days",
                "2. Loyalty Programs: Reward frequent purchasers",
                "3. Personalized Offers: Based on purchase history",
                "4. Early Warning System: Monitor engagement metrics",
                "5. Win-back Campaigns: For customers at 60-90 days inactive"
            ],
            'Priority Actions': [
                "🔴 Immediate: Contact customers predicted to churn with special offers",
                "🟠 This Week: Launch re-engagement email campaign",
                "🟡 This Month: Implement loyalty point system",
                "🟢 Ongoing: Monitor at-risk segments weekly"
            ]
        }
        
        for category, items in insights.items():
            print(f"\n📌 {category}:")
            for item in items:
                print(f"   {item}")
        
        return insights
    
    def generate_visualizations(self, y_test, y_prob, cm):
        """Generate model performance visualizations"""
        import os
        os.makedirs('outputs', exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. Feature Importance
        top_features = self.feature_importance.head(10)
        axes[0, 0].barh(top_features['feature'], top_features['importance'], color='steelblue')
        axes[0, 0].set_xlabel('Importance')
        axes[0, 0].set_title('Top 10 Feature Importance')
        axes[0, 0].invert_yaxis()
        
        # 2. Confusion Matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
                   xticklabels=['Active', 'Churned'],
                   yticklabels=['Active', 'Churned'])
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Actual')
        axes[0, 1].set_title('Confusion Matrix')
        
        # 3. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        axes[1, 0].plot(fpr, tpr, 'b-', label=f'ROC (AUC = {self.metrics["test_auc"]:.3f})')
        axes[1, 0].plot([0, 1], [0, 1], 'r--', label='Random')
        axes[1, 0].set_xlabel('False Positive Rate')
        axes[1, 0].set_ylabel('True Positive Rate')
        axes[1, 0].set_title('ROC Curve')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # 4. Model Performance Metrics
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
        metrics_values = [
            self.metrics['test_accuracy'],
            self.metrics['test_precision'],
            self.metrics['test_recall'],
            self.metrics['test_f1'],
            self.metrics['test_auc']
        ]
        
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']
        bars = axes[1, 1].bar(metrics_names, metrics_values, color=colors)
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_title('Model Performance Metrics')
        
        for bar, value in zip(bars, metrics_values):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                          f'{value:.2%}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('outputs/churn_model_performance.png', dpi=150)
        plt.close()
        
        print("\n✅ Visualizations saved to 'outputs/churn_model_performance.png'")
    
    def run_full_pipeline(self, customers_df):
        """Run complete churn prediction pipeline"""
        print("\n" + "=" * 60)
        print("CUSTOMER CHURN PREDICTION SYSTEM")
        print("=" * 60)
        
        # Prepare features
        X, y, feature_columns = self.prepare_features(customers_df)
        
        # Train model
        model, metrics = self.train_model(X, y)
        
        # Get insights
        insights = self.get_churn_insights()
        
        print("\n" + "=" * 60)
        print("CHURN PREDICTION COMPLETE")
        print("=" * 60)
        
        return model, metrics, insights

if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load data
    print("Loading customer data...")
    customers = pd.read_csv('data/customers.csv')
    
    # Run churn prediction
    predictor = ChurnPredictor()
    model, metrics, insights = predictor.run_full_pipeline(customers)

