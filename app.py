"""
Streamlit Web Application
Interactive dashboard for E-Commerce Analytics & Churn Prediction
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from datetime import datetime, timedelta

# Page Configuration
st.set_page_config(
    page_title="E-Commerce Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        padding: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
    }
    .insight-box {
        background-color: #e8f4fd;
        border-left: 4px solid #1f77b4;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load Data Functions
@st.cache_data
def load_data():
    try:
        transactions = pd.read_csv('data/transactions.csv')
        customers = pd.read_csv('data/customers.csv')
        
        # Convert date columns
        transactions['transaction_date'] = pd.to_datetime(transactions['transaction_date'])
        customers['signup_date'] = pd.to_datetime(customers['signup_date'])
        
        return transactions, customers
    except FileNotFoundError:
        return None, None

@st.cache_resource
def load_model():
    """Load trained model"""
    try:
        model = joblib.load('models/churn_model.pkl')
        scaler = joblib.load('models/feature_scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        return None, None

# Sidebar Navigation
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "📈 Revenue Analytics", "👥 Customer Segments", "🔮 Churn Prediction", "📋 RFM Analysis", "📊 KPI Dashboard"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ About")
st.sidebar.info("""
This dashboard provides real-time insights into customer behavior, 
revenue trends, and churn prediction for the E-Commerce platform.
""")

# Load Data
transactions, customers = load_data()

if transactions is None or customers is None:
    st.title("⚠️ Data Not Found")
    st.warning("Please run the data generator first to create the dataset.")
    st.code("python data_generator.py", language="bash")
    st.stop()

# ==================== HOME PAGE ====================
if page == "🏠 Home":
    st.markdown('<p class="main-header">E-Commerce Analytics & Churn Prediction System</p>', unsafe_allow_html=True)
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_revenue = transactions['final_amount'].sum()
    total_customers = len(customers)
    churn_rate = customers['churned'].mean() * 100
    avg_order_value = transactions['final_amount'].mean()
    
    with col1:
        st.metric("💰 Total Revenue", f"${total_revenue:,.0f}")
    with col2:
        st.metric("👥 Total Customers", f"{total_customers:,}")
    with col3:
        st.metric("⚠️ Churn Rate", f"{churn_rate:.1f}%")
    with col4:
        st.metric("🛒 Avg Order Value", f"${avg_order_value:.2f}")
    
    st.markdown("---")
    
    # Overview Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📦 Revenue by Category")
        category_revenue = transactions.groupby('product_category')['final_amount'].sum().sort_values(ascending=True)
        fig = px.bar(category_revenue, x=category_revenue.values, y=category_revenue.index, 
                    orientation='h', color=category_revenue.values,
                    color_continuous_scale='Blues')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 👥 Customer Segments")
        segment_counts = customers['segment'].value_counts()
        fig = px.pie(values=segment_counts.values, names=segment_counts.index, 
                    hole=0.4, color=segment_counts.values,
                    color_discrete_sequence=px.colors.qualitative.Set3)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Monthly Trend
    st.markdown("### 📈 Monthly Revenue Trend")
    transactions['month'] = transactions['transaction_date'].dt.to_period('M').astype(str)
    monthly_revenue = transactions.groupby('month')['final_amount'].sum().reset_index()
    
    fig = px.line(monthly_revenue, x='month', y='final_amount', markers=True)
    fig.update_traces(line_color='#1f77b4', line_width=3)
    fig.update_layout(xaxis_title="Month", yaxis_title="Revenue ($)", height=400)
    st.plotly_chart(fig, use_container_width=True)

# ==================== REVENUE ANALYTICS ====================
elif page == "📈 Revenue Analytics":
    st.markdown('<p class="sub-header">📈 Revenue Analytics</p>', unsafe_allow_html=True)
    
    # Revenue Metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("💵 Total Revenue", f"${transactions['final_amount'].sum():,.2f}")
    with col2:
        st.metric("🛒 Total Transactions", f"{len(transactions):,}")
    with col3:
        st.metric("📊 Avg Order Value", f"${transactions['final_amount'].mean():,.2f}")
    
    st.markdown("---")
    
    # Revenue by Category
    st.markdown("### 📦 Revenue by Product Category")
    category_revenue = transactions.groupby('product_category').agg({
        'final_amount': ['sum', 'mean', 'count']
    }).round(2)
    category_revenue.columns = ['Total Revenue', 'Avg Order', 'Orders']
    category_revenue = category_revenue.sort_values('Total Revenue', ascending=False)
    
    fig = px.bar(category_revenue, x=category_revenue.index, y='Total Revenue',
                color=category_revenue['Total Revenue'], color_continuous_scale='Viridis')
    fig.update_layout(xaxis_title="Category", yaxis_title="Revenue ($)", height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Revenue by Payment Method
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💳 Revenue by Payment Method")
        payment_revenue = transactions.groupby('payment_method')['final_amount'].sum()
        fig = px.pie(values=payment_revenue.values, names=payment_revenue.index,
                    hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 🚚 Shipping Type Distribution")
        shipping_counts = transactions['shipping_type'].value_counts()
        fig = px.bar(shipping_counts, x=shipping_counts.index, y=shipping_counts.values,
                    color=shipping_counts.values, color_continuous_scale='Blues')
        fig.update_layout(xaxis_title="Shipping Type", yaxis_title="Count", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Order Status
    st.markdown("### 📋 Order Status Distribution")
    status_counts = transactions['order_status'].value_counts()
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.pie(values=status_counts.values, names=status_counts.index,
                    color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.dataframe(status_counts, use_container_width=True)

# ==================== CUSTOMER SEGMENTS ====================
elif page == "👥 Customer Segments":
    st.markdown('<p class="sub-header">👥 Customer Segmentation Analysis</p>', unsafe_allow_html=True)
    
    # Segment Overview
    col1, col2, col3, col4 = st.columns(4)
    
    segment_counts = customers['segment'].value_counts()
    
    with col1:
        st.metric("Total Customers", f"{len(customers):,}")
    with col2:
        st.metric("Segments", f"{len(segment_counts)}")
    with col3:
        st.metric("Avg Age", f"{customers['age'].mean():.0f}")
    with col4:
        st.metric("Avg Tenure (days)", f"{(pd.to_datetime('now') - customers['signup_date']).dt.days.mean():.0f}")
    
    st.markdown("---")
    
    # Segment Distribution
    st.markdown("### 🎯 Customer Segment Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(segment_counts, x=segment_counts.index, y=segment_counts.values,
                    color=segment_counts.values, color_continuous_scale='RdYlGn_r')
        fig.update_layout(xaxis_title="Segment", yaxis_title="Count", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Segment details
        segment_details = customers.groupby('segment').agg({
            'customer_id': 'count',
            'total_spent': 'mean',
            'total_transactions': 'mean',
            'age': 'mean'
        }).round(2)
        segment_details.columns = ['Count', 'Avg Spent', 'Avg Transactions', 'Avg Age']
        st.dataframe(segment_details.sort_values('Count', ascending=False), use_container_width=True)
    
    # Geographic Distribution
    st.markdown("### 🌍 Customer Distribution by Location")
    location_counts = customers['location'].value_counts().head(10)
    
    fig = px.bar(location_counts, x=location_counts.values, y=location_counts.index,
                orientation='h', color=location_counts.values, color_continuous_scale='Blues')
    fig.update_layout(xaxis_title="Count", yaxis_title="Location", height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Segment by Gender
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👫 Segment by Gender")
        gender_segment = customers.groupby(['segment', 'gender']).size().unstack(fill_value=0)
        fig = px.bar(gender_segment, barmode='group')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Location Distribution")
        st.dataframe(location_counts, use_container_width=True)

# ==================== CHURN PREDICTION ====================
elif page == "🔮 Churn Prediction":
    st.markdown('<p class="sub-header">🔮 Customer Churn Prediction</p>', unsafe_allow_html=True)
    
    model, scaler = load_model()
    
    if model is None:
        st.warning("⚠️ Model not found. Please run the churn prediction module first.")
        st.code("python churn_prediction.py", language="bash")
        st.stop()
    
    # Churn Overview
    col1, col2, col3 = st.columns(3)
    
    churned = customers[customers['churned'] == 1]
    active = customers[customers['churned'] == 0]
    
    with col1:
        st.metric("Total Customers", f"{len(customers):,}")
    with col2:
        st.metric("⚠️ Churned", f"{len(churned):,}")
    with col3:
        st.metric("✅ Active", f"{len(active):,}")
    
    # Churn Rate by Segment
    st.markdown("### 📊 Churn Rate by Segment")
    churn_by_segment = customers.groupby('segment')['churned'].mean() * 100
    churn_by_segment = churn_by_segment.sort_values(ascending=False)
    
    fig = px.bar(churn_by_segment, x=churn_by_segment.index, y=churn_by_segment.values,
                color=churn_by_segment.values, color_continuous_scale='Reds')
    fig.update_layout(xaxis_title="Segment", yaxis_title="Churn Rate (%)", height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Churned vs Active Comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 👤 Churned Customer Profile")
        st.markdown(f"""
        <div class="warning-box">
        <b>Average Metrics:</b><br>
        • Days Since Last Purchase: {churned['days_since_last_purchase'].mean():.1f}<br>
        • Total Spent: ${churned['total_spent'].mean():,.2f}<br>
        • Total Transactions: {churned['total_transactions'].mean():.1f}<br>
        • Avg Order Value: ${churned['avg_order_value'].mean():,.2f}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 👤 Active Customer Profile")
        st.markdown(f"""
        <div class="success-box">
        <b>Average Metrics:</b><br>
        • Days Since Last Purchase: {active['days_since_last_purchase'].mean():.1f}<br>
        • Total Spent: ${active['total_spent'].mean():,.2f}<br>
        • Total Transactions: {active['total_transactions'].mean():.1f}<br>
        • Avg Order Value: ${active['avg_order_value'].mean():,.2f}
        </div>
        """, unsafe_allow_html=True)
    
    # Individual Prediction
    st.markdown("---")
    st.markdown("### 🔮 Predict Churn for a Customer")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tenure = st.number_input("Tenure (days)", min_value=1, value=365)
        total_txns = st.number_input("Total Transactions", min_value=1, value=10)
    
    with col2:
        total_spent = st.number_input("Total Spent ($)", min_value=0.0, value=500.0)
        avg_order = st.number_input("Avg Order Value ($)", min_value=0.0, value=50.0)
    
    with col3:
        days_since = st.number_input("Days Since Last Purchase", min_value=0, value=30)
        age = st.number_input("Age", min_value=18, value=35)
    
    if st.button("Predict Churn"):
        # Prepare features (simplified)
        features = np.array([[tenure, total_txns, total_spent, avg_order, days_since,
                            total_txns/(tenure/30+1), total_spent/(tenure/30+1),
                            total_txns*0.3 + total_spent/1000*0.4 + (1-days_since/365)*0.3,
                            1 if days_since > 60 else 0,
                            1 if total_txns < 3 else 0,
                            1 if total_spent < 50 else 0,
                            age]])
        
        try:
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            
            if prediction == 1:
                st.error(f"⚠️ Customer is likely to CHURN (Probability: {probability*100:.1f}%)")
                st.markdown("### 💡 Recommendations:")
                st.markdown("""
                - Send personalized re-engagement offer
                - Provide loyalty rewards
                - Offer exclusive discount
                """)
            else:
                st.success(f"✅ Customer is likely to STAY (Probability: {(1-probability)*100:.1f}%)")
        except Exception as e:
            st.error(f"Error making prediction: {e}")

# ==================== RFM ANALYSIS ====================
elif page == "📋 RFM Analysis":
    st.markdown('<p class="sub-header">📋 RFM (Recency, Frequency, Monetary) Analysis</p>', unsafe_allow_html=True)
    
    # Try to load RFM data
    try:
        rfm_df = pd.read_csv('outputs/rfm_analysis.csv')
        
        st.markdown("### 🎯 RFM Segment Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            segment_counts = rfm_df['Segment'].value_counts()
            fig = px.bar(segment_counts, x=segment_counts.index, y=segment_counts.values,
                        color=segment_counts.values, color_continuous_scale='Spectral')
            fig.update_layout(xaxis_title="Segment", yaxis_title="Count", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(segment_counts, use_container_width=True)
        
        # RFM Scores Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 R Score Distribution (Recency)")
            fig = px.histogram(rfm_df, x='R_Score', nbins=5, color_discrete_sequence=['#1f77b4'])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### 📊 F Score Distribution (Frequency)")
            fig = px.histogram(rfm_df, x='F_Score', nbins=5, color_discrete_sequence=['#2ca02c'])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        
        # Segment Value
        st.markdown("### 💰 Revenue by RFM Segment")
        segment_value = rfm_df.groupby('Segment')['monetary'].sum().sort_values(ascending=False)
        
        fig = px.bar(segment_value, x=segment_value.index, y=segment_value.values,
                    color=segment_value.values, color_continuous_scale='Gold')
        fig.update_layout(xaxis_title="Segment", yaxis_title="Total Revenue ($)", height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    except FileNotFoundError:
        st.warning("⚠️ RFM analysis not found. Please run the RFM segmentation module first.")
        st.code("python rfm_segmentation.py", language="bash")

# ==================== KPI DASHBOARD ====================
elif page == "📊 KPI Dashboard":
    st.markdown('<p class="sub-header">📊 Key Performance Indicators Dashboard</p>', unsafe_allow_html=True)
    
    # Calculate KPIs
    mrr = transactions.groupby(transactions['transaction_date'].dt.to_period('M'))['final_amount'].sum().mean()
    clv = (transactions['final_amount'].mean() * 
           (transactions.groupby('customer_id').size().mean()) * 24)
    cac = 50  # Estimated
    churn_rate = customers['churned'].mean() * 100
    retention_rate = 100 - churn_rate
    
    # Top KPIs
    st.markdown("### 🎯 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("💹 MRR", f"${mrr:,.2f}", delta="Monthly Avg")
    with col2:
        st.metric("💎 CLV", f"${clv:,.2f}", delta="Lifetime Value")
    with col3:
        st.metric("📊 CLV:CAC", f"{clv/cac:.1f}:1", delta="Target > 3:1")
    with col4:
        st.metric("✅ Retention", f"{retention_rate:.1f}%", delta="Target > 80%")
    
    # Additional Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("👥 Active Customers", f"{len(customers[customers['churned']==0]):,}")
    with col2:
        st.metric("⚠️ Churned", f"{len(customers[customers['churned']==1]):,}")
    with col3:
        st.metric("🛒 Total Orders", f"{len(transactions):,}")
    with col4:
        st.metric("📦 Products Sold", f"{transactions['quantity'].sum():,}")
    
    st.markdown("---")
    
    # KPI Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📈 Monthly Revenue Trend")
        transactions['month'] = transactions['transaction_date'].dt.to_period('M').astype(str)
        monthly_revenue = transactions.groupby('month')['final_amount'].sum()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly_revenue.index, y=monthly_revenue.values,
                               mode='lines+markers', name='Revenue',
                               line=dict(color='#1f77b4', width=3)))
        fig.add_trace(go.Scatter(x=monthly_revenue.index, y=[mrr]*len(monthly_revenue),
                               mode='lines', name='MRR Average',
                               line=dict(color='#ff7f0e', width=2, dash='dash')))
        fig.update_layout(xaxis_title="Month", yaxis_title="Revenue ($)", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 👥 Customer Growth")
        customers['signup_month'] = customers['signup_date'].dt.to_period('M').astype(str)
        monthly_customers = customers.groupby('signup_month')['customer_id'].count().cumsum()
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly_customers.index, y=monthly_customers.values,
                               mode='lines+markers', name='Customers',
                               line=dict(color='#2ca02c', width=3)))
        fig.update_layout(xaxis_title="Month", yaxis_title="Cumulative Customers", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Performance Summary
    st.markdown("### 📊 Performance Summary")
    
    # Create summary table
    kpi_data = {
        'KPI': ['MRR', 'CLV', 'CAC', 'CLV:CAC Ratio', 'Churn Rate', 'Retention Rate', 
                'Avg Order Value', 'Customer Lifetime (months)'],
        'Value': [f"${mrr:,.2f}", f"${clv:,.2f}", f"${cac:.2f}", f"{clv/cac:.1f}:1",
                 f"{churn_rate:.1f}%", f"{retention_rate:.1f}%",
                 f"${transactions['final_amount'].mean():,.2f}", "24"],
        'Target': ['$100,000+', '$1,200+', '<$50', '>3:1', '<15%', '>85%',
                  '$75+', '24+'],
        'Status': ['✅' if mrr > 100000 else '⚠️',
                  '✅' if clv > 1200 else '⚠️',
                  '✅' if cac < 50 else '⚠️',
                  '✅' if clv/cac > 3 else '⚠️',
                  '✅' if churn_rate < 15 else '⚠️',
                  '⚠️' if retention_rate < 85 else '✅',
                  '✅' if transactions['final_amount'].mean() > 75 else '⚠️',
                  '✅']
    }
    
    kpi_df = pd.DataFrame(kpi_data)
    st.table(kpi_df)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>📊 E-Commerce Analytics & Churn Prediction System | Built with Streamlit</p>
    </div>
    """, 
    unsafe_allow_html=True
)

