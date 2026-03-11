# E-Commerce Analytics & Churn Prediction System

End-to-End E-Commerce Analytics Platform with customer segmentation, churn prediction, and interactive dashboards.

## 📊 Project Overview

This project analyzes 50,000+ transaction records to identify customer behavior patterns and revenue drivers. It includes:
- RFM (Recency, Frequency, Monetary) segmentation
- Machine Learning-based churn prediction (Random Forest)
- Interactive Streamlit dashboard
- PowerBI-ready data exports
- Comprehensive EDA

## 🛠️ Tech Stack

- **Python** - Core programming language
- **Pandas, NumPy** - Data manipulation
- **Scikit-Learn** - Machine Learning (Random Forest)
- **Plotly** - Interactive visualizations
- **Streamlit** - Web application framework
- **PowerBI** - Business intelligence dashboards

## 📁 Project Structure

```
Project2/
├── app.py                    # Streamlit web application
├── main.py                   # Main execution script
├── data_generator.py         # Synthetic data generator (50K+ records)
├── data_analysis.py          # Exploratory Data Analysis
├── rfm_segmentation.py       # RFM customer segmentation
├── churn_prediction.py       # ML churn prediction model
├── powerbi_export.py         # PowerBI data exports
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/                     # Generated data files
├── outputs/                  # Analysis outputs
├── models/                   # Trained ML models
└── powerbi_data/            # PowerBI-ready datasets
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline
```bash
python main.py
```

This will:
- Generate 50,000+ transaction records
- Perform exploratory data analysis
- Create RFM customer segments
- Train churn prediction model (85%+ accuracy)
- Export PowerBI-ready datasets

### 3. Launch Streamlit Dashboard
```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 📈 Key Features

### Customer Segmentation (RFM)
- **Champions**: Best customers - high value, recent, frequent
- **Loyal Customers**: Consistent buyers
- **Potential Loyalists**: Recent customers with growth potential
- **New Customers**: Recently acquired
- **At-Risk**: Inactive customers needing attention
- **Lost**: Churned customers

### Churn Prediction
- Random Forest Classifier
- 85%+ accuracy
- Key predictive features:
  - Days since last purchase
  - Transaction frequency
  - Total spending
  - Customer tenure

### KPIs Tracked
- **MRR** - Monthly Recurring Revenue
- **CLV** - Customer Lifetime Value
- **CAC** - Customer Acquisition Cost
- **Churn Rate** - Customer attrition
- **Retention Rate** - Customer retention

## 📊 Dashboard Screens

1. **Home** - Overview with key metrics and charts
2. **Revenue Analytics** - Revenue by category, payment, shipping
3. **Customer Segments** - RFM segment analysis
4. **Churn Prediction** - ML predictions and insights
5. **RFM Analysis** - Detailed RFM metrics
6. **KPI Dashboard** - All KPIs with targets

## 🔧 PowerBI Integration

Export data to PowerBI:
```bash
python powerbi_export.py
```

Files exported:
- `dim_date.csv` - Date dimension
- `dim_product.csv` - Product dimension
- `dim_customer.csv` - Customer dimension
- `fact_transactions.csv` - Transaction facts
- `fact_monthly_metrics.csv` - Monthly KPIs
- `fact_churn.csv` - Churn analysis data

## 📝 Sample Data

The system generates synthetic data including:
- 10,000 customers
- 50,000+ transactions
- 10 product categories
- Multiple payment methods
- Customer demographics

## 🎯 Results

- **Customer Segmentation**: 9 distinct RFM segments
- **Churn Accuracy**: ~85%+
- **Revenue Insights**: Category and trend analysis
- **Actionable Recommendations**: Marketing strategies per segment

## 📌 Requirements

- Python 3.8+
- 4GB RAM minimum
- Windows/Mac/Linux

## 📄 License

This project is for demonstration purposes.

## 👤 Author

E-Commerce Analytics Team

---

**Note**: Run `python data_generator.py` first if you need to regenerate the dataset.

