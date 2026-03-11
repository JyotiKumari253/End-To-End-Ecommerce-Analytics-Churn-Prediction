"""
Main Execution Script
End-to-End E-Commerce Analytics & Churn Prediction System

This script runs the complete pipeline:
1. Data Generation
2. Exploratory Data Analysis
3. RFM Segmentation
4. Churn Prediction Model
5. PowerBI Data Export
"""

import os
import sys

def print_banner():
    """Print project banner"""
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║     E-COMMERCE ANALYTICS & CHURN PREDICTION SYSTEM                           ║
║                                                                              ║
║     Tech Stack: Python, SQL, Scikit-Learn, PowerBI, Streamlit              ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    directories = ['data', 'outputs', 'models', 'powerbi_data']
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✅ {directory}/")

def step1_generate_data():
    """Step 1: Generate synthetic data"""
    print("\n" + "="*80)
    print("STEP 1: DATA GENERATION")
    print("="*80)
    
    from data_generator import generate_all_data
    
    try:
        customers, transactions = generate_all_data()
        print("\n✅ Data generation complete!")
        return customers, transactions
    except Exception as e:
        print(f"❌ Error in data generation: {e}")
        return None, None

def step2_eda(transactions, customers):
    """Step 2: Exploratory Data Analysis"""
    print("\n" + "="*80)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*80)
    
    from data_analysis import EcommerceAnalyzer
    
    try:
        analyzer = EcommerceAnalyzer(transactions, customers)
        stats, kpis = analyzer.run_full_analysis()
        
        # Generate visualizations
        analyzer.generate_visualizations()
        
        print("\n✅ EDA complete!")
        return stats, kpis
    except Exception as e:
        print(f"❌ Error in EDA: {e}")
        return None, None

def step3_rfm_analysis(transactions):
    """Step 3: RFM Segmentation"""
    print("\n" + "="*80)
    print("STEP 3: RFM SEGMENTATION")
    print("="*80)
    
    from rfm_segmentation import RFMSegmentation
    
    try:
        rfm_analyzer = RFMSegmentation(transactions)
        rfm_df, segment_value = rfm_analyzer.run_full_rfm_analysis()
        
        print("\n✅ RFM Segmentation complete!")
        return rfm_df, segment_value
    except Exception as e:
        print(f"❌ Error in RFM Analysis: {e}")
        return None, None

def step4_churn_prediction(customers):
    """Step 4: Churn Prediction Model"""
    print("\n" + "="*80)
    print("STEP 4: CHURN PREDICTION MODEL")
    print("="*80)
    
    from churn_prediction import ChurnPredictor
    
    try:
        predictor = ChurnPredictor()
        model, metrics, insights = predictor.run_full_pipeline(customers)
        
        print("\n✅ Churn Prediction complete!")
        print(f"\n🎯 Model Accuracy: {metrics['test_accuracy']*100:.2f}%")
        return model, metrics, insights
    except Exception as e:
        print(f"❌ Error in Churn Prediction: {e}")
        return None, None, None

def step5_powerbi_export(transactions, customers):
    """Step 5: PowerBI Data Export"""
    print("\n" + "="*80)
    print("STEP 5: POWERBI DATA EXPORT")
    print("="*80)
    
    from powerbi_export import PowerBIExporter
    
    try:
        exporter = PowerBIExporter(transactions, customers)
        datasets = exporter.export_all('powerbi_data')
        
        print("\n✅ PowerBI Export complete!")
        return datasets
    except Exception as e:
        print(f"❌ Error in PowerBI Export: {e}")
        return None

def step6_run_streamlit():
    """Step 6: Run Streamlit App"""
    print("\n" + "="*80)
    print("STEP 6: STREAMLIT APPLICATION")
    print("="*80)
    
    print("\n✅ To run the Streamlit dashboard:")
    print("   Run the following command in your terminal:")
    print("   >>> streamlit run app.py")
    print("\n   The dashboard will open in your default web browser.")
    print("="*80)

def main():
    """Main execution function"""
    print_banner()
    
    # Create directories
    create_directories()
    
    # Step 1: Generate Data
    customers, transactions = step1_generate_data()
    
    if transactions is None or customers is None:
        print("\n❌ Data generation failed. Please check errors above.")
        return
    
    # Step 2: EDA
    stats, kpis = step2_eda(transactions, customers)
    
    # Step 3: RFM Analysis
    rfm_df, segment_value = step3_rfm_analysis(transactions)
    
    # Step 4: Churn Prediction
    model, metrics, insights = step4_churn_prediction(customers)
    
    # Step 5: PowerBI Export
    datasets = step5_powerbi_export(transactions, customers)
    
    # Summary
    print("\n" + "="*80)
    print("PROJECT EXECUTION COMPLETE!")
    print("="*80)
    
    print("\n📊 SUMMARY:")
    print(f"   • Total Transactions: {len(transactions):,}")
    print(f"   • Total Customers: {len(customers):,}")
    print(f"   • Churn Rate: {customers['churned'].mean()*100:.2f}%")
    if metrics:
        print(f"   • Model Accuracy: {metrics['test_accuracy']*100:.2f}%")
    
    print("\n📁 OUTPUT FILES:")
    print("   • data/customers.csv")
    print("   • data/transactions.csv")
    print("   • outputs/eda_visualizations.png")
    print("   • outputs/rfm_analysis.csv")
    print("   • outputs/churn_model_performance.png")
    print("   • models/churn_model.pkl")
    print("   • powerbi_data/*.csv")
    
    print("\n🚀 NEXT STEPS:")
    print("   1. Run Streamlit: streamlit run app.py")
    print("   2. Open PowerBI and import files from powerbi_data/")
    print("   3. Create dashboards using the exported datasets")
    
    return {
        'transactions': transactions,
        'customers': customers,
        'stats': stats,
        'kpis': kpis,
        'rfm_df': rfm_df,
        'segment_value': segment_value,
        'model': model,
        'metrics': metrics,
        'datasets': datasets
    }

if __name__ == "__main__":
    results = main()
