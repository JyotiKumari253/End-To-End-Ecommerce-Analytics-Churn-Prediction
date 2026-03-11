"""
Data Analysis Module
Performs Exploratory Data Analysis (EDA) on e-commerce data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

class EcommerceAnalyzer:
    """EDA Class for E-Commerce Analytics"""
    
    def __init__(self, transactions_df, customers_df):
        self.transactions = transactions_df
        self.customers = customers_df
        self.summary_stats = {}
    
    def basic_statistics(self):
        """Calculate basic statistics"""
        print("=" * 60)
        print("BASIC STATISTICS")
        print("=" * 60)
        
        # Transaction statistics
        print("\n📊 TRANSACTION STATISTICS:")
        print(f"  Total Transactions: {len(self.transactions):,}")
        print(f"  Total Revenue: ${self.transactions['final_amount'].sum():,.2f}")
        print(f"  Average Order Value: ${self.transactions['final_amount'].mean():,.2f}")
        print(f"  Median Order Value: ${self.transactions['final_amount'].median():,.2f}")
        print(f"  Min Order: ${self.transactions['final_amount'].min():,.2f}")
        print(f"  Max Order: ${self.transactions['final_amount'].max():,.2f}")
        
        # Customer statistics
        print("\n👥 CUSTOMER STATISTICS:")
        print(f"  Total Customers: {len(self.customers):,}")
        print(f"  Unique Customers: {self.transactions['customer_id'].nunique():,}")
        print(f"  Average Transactions per Customer: {len(self.transactions) / self.transactions['customer_id'].nunique():.2f}")
        
        # Time-based statistics
        self.transactions['transaction_date'] = pd.to_datetime(self.transactions['transaction_date'])
        print(f"\n📅 TIME PERIOD:")
        print(f"  Start Date: {self.transactions['transaction_date'].min()}")
        print(f"  End Date: {self.transactions['transaction_date'].max()}")
        
        # Store summary
        self.summary_stats = {
            'total_transactions': len(self.transactions),
            'total_revenue': self.transactions['final_amount'].sum(),
            'avg_order_value': self.transactions['final_amount'].mean(),
            'unique_customers': self.transactions['customer_id'].nunique()
        }
        
        return self.summary_stats
    
    def revenue_analysis(self):
        """Analyze revenue by different dimensions"""
        print("\n" + "=" * 60)
        print("REVENUE ANALYSIS")
        print("=" * 60)
        
        # Revenue by category
        print("\n📦 REVENUE BY PRODUCT CATEGORY:")
        category_revenue = self.transactions.groupby('product_category')['final_amount'].agg(['sum', 'count', 'mean'])
        category_revenue = category_revenue.sort_values('sum', ascending=False)
        category_revenue.columns = ['Total Revenue', 'Transactions', 'Avg Order']
        
        for idx, row in category_revenue.iterrows():
            print(f"  {idx:20s}: ${row['Total Revenue']:>12,.2f} ({row['Transactions']:>5,} orders)")
        
        # Revenue by month
        self.transactions['month'] = self.transactions['transaction_date'].dt.to_period('M')
        monthly_revenue = self.transactions.groupby('month')['final_amount'].sum()
        
        print("\n📈 MONTHLY REVENUE:")
        for month, revenue in monthly_revenue.items():
            print(f"  {month}: ${revenue:,.2f}")
        
        # Payment method analysis
        print("\n💳 REVENUE BY PAYMENT METHOD:")
        payment_revenue = self.transactions.groupby('payment_method')['final_amount'].sum()
        payment_revenue = payment_revenue.sort_values(ascending=False)
        
        for method, revenue in payment_revenue.items():
            print(f"  {method:15s}: ${revenue:>12,.2f}")
        
        return category_revenue, monthly_revenue
    
    def customer_segmentation_analysis(self):
        """Analyze customer segments"""
        print("\n" + "=" * 60)
        print("CUSTOMER SEGMENTATION ANALYSIS")
        print("=" * 60)
        
        # Segment distribution
        print("\n🎯 CUSTOMER SEGMENT DISTRIBUTION:")
        segment_counts = self.customers['segment'].value_counts()
        
        for segment, count in segment_counts.items():
            pct = count / len(self.customers) * 100
            print(f"  {segment:15s}: {count:>6,} ({pct:>5.1f}%)")
        
        # Segment revenue analysis
        print("\n💰 REVENUE BY CUSTOMER SEGMENT:")
        segment_txn = self.transactions.merge(
            self.customers[['customer_id', 'segment']], 
            on='customer_id'
        )
        segment_revenue = segment_txn.groupby('segment')['final_amount'].sum()
        segment_revenue = segment_revenue.sort_values(ascending=False)
        
        for segment, revenue in segment_revenue.items():
            print(f"  {segment:15s}: ${revenue:>15,.2f}")
        
        # Location analysis
        print("\n🌍 CUSTOMER DISTRIBUTION BY LOCATION:")
        location_counts = self.customers['location'].value_counts().head(10)
        
        for location, count in location_counts.items():
            print(f"  {location:20s}: {count:>6,}")
        
        return segment_counts, segment_revenue
    
    def churn_analysis(self):
        """Analyze customer churn"""
        print("\n" + "=" * 60)
        print("CHURN ANALYSIS")
        print("=" * 60)
        
        churned = self.customers[self.customers['churned'] == 1]
        active = self.customers[self.customers['churned'] == 0]
        
        print(f"\n⚠️  CHURN STATISTICS:")
        print(f"  Total Customers: {len(self.customers):,}")
        print(f"  Churned Customers: {len(churned):,}")
        print(f"  Active Customers: {len(active):,}")
        print(f"  Churn Rate: {len(churned) / len(self.customers) * 100:.2f}%")
        
        # Churn by segment
        print("\n📊 CHURN RATE BY SEGMENT:")
        churn_by_segment = self.customers.groupby('segment')['churned'].agg(['sum', 'count', 'mean'])
        churn_by_segment.columns = ['Churned', 'Total', 'Churn Rate']
        churn_by_segment = churn_by_segment.sort_values('Churn Rate', ascending=False)
        
        for idx, row in churn_by_segment.iterrows():
            print(f"  {idx:15s}: {row['Churned']:>5.0f} / {row['Total']:>5.0f} ({row['Churn Rate']*100:>5.1f}%)")
        
        # Churned customer characteristics
        print("\n👤 CHURNED CUSTOMER PROFILE:")
        print(f"  Average Days Since Last Purchase: {churned['days_since_last_purchase'].mean():.1f}")
        print(f"  Average Total Spent: ${churned['total_spent'].mean():,.2f}")
        print(f"  Average Total Transactions: {churned['total_transactions'].mean():.1f}")
        
        print("\n👤 ACTIVE CUSTOMER PROFILE:")
        print(f"  Average Days Since Last Purchase: {active['days_since_last_purchase'].mean():.1f}")
        print(f"  Average Total Spent: ${active['total_spent'].mean():,.2f}")
        print(f"  Average Total Transactions: {active['total_transactions'].mean():.1f}")
        
        return churn_by_segment
    
    def product_analysis(self):
        """Analyze product performance"""
        print("\n" + "=" * 60)
        print("PRODUCT ANALYSIS")
        print("=" * 60)
        
        # Top selling products
        print("\n🏆 TOP 10 PRODUCTS BY REVENUE:")
        product_revenue = self.transactions.groupby('product_name')['final_amount'].sum()
        product_revenue = product_revenue.sort_values(ascending=False).head(10)
        
        for i, (product, revenue) in enumerate(product_revenue.items(), 1):
            print(f"  {i:2d}. {product:25s}: ${revenue:>12,.2f}")
        
        # Order status analysis
        print("\n📋 ORDER STATUS DISTRIBUTION:")
        status_counts = self.transactions['order_status'].value_counts()
        
        for status, count in status_counts.items():
            pct = count / len(self.transactions) * 100
            print(f"  {status:15s}: {count:>6,} ({pct:>5.1f}%)")
        
        # Shipping analysis
        print("\n🚚 SHIPPING TYPE DISTRIBUTION:")
        shipping_counts = self.transactions['shipping_type'].value_counts()
        
        for shipping, count in shipping_counts.items():
            pct = count / len(self.transactions) * 100
            print(f"  {shipping:15s}: {count:>6,} ({pct:>5.1f}%)")
        
        return product_revenue, status_counts
    
    def kpi_calculations(self):
        """Calculate key performance indicators"""
        print("\n" + "=" * 60)
        print("KEY PERFORMANCE INDICATORS (KPIs)")
        print("=" * 60)
        
        # Monthly Recurring Revenue (MRR)
        self.transactions['month'] = self.transactions['transaction_date'].dt.to_period('M')
        monthly_revenue = self.transactions.groupby('month')['final_amount'].sum()
        mrr = monthly_revenue.mean()
        
        print(f"\n💹 MONTHLY RECURRING REVENUE (MRR):")
        print(f"  Average Monthly Revenue: ${mrr:,.2f}")
        
        # Customer Lifetime Value (CLV)
        avg_customer_lifetime = 24  # months
        avg_order_value = self.transactions['final_amount'].mean()
        purchase_frequency = len(self.transactions) / self.transactions['customer_id'].nunique()
        clv = avg_customer_lifetime * avg_order_value * purchase_frequency
        
        print(f"\n💎 CUSTOMER LIFETIME VALUE (CLV):")
        print(f"  Estimated CLV: ${clv:,.2f}")
        
        # Customer Acquisition Cost (CAC) - estimated
        cac = 50  # estimated
        
        print(f"\n🎯 CUSTOMER ACQUISITION COST (CAC):")
        print(f"  Estimated CAC: ${cac:,.2f}")
        
        # CLV/CAC Ratio
        clv_cac_ratio = clv / cac
        print(f"\n📊 CLV/CAC RATIO: {clv_cac_ratio:.2f}:1")
        
        # Churn Rate
        churn_rate = self.customers['churned'].mean()
        
        print(f"\n⚠️  CHURN RATE: {churn_rate*100:.2f}%")
        
        # Retention Rate
        retention_rate = 1 - churn_rate
        print(f"✅ RETENTION RATE: {retention_rate*100:.2f}%")
        
        # Net Revenue Retention
        print(f"\n💰 NET REVENUE RETENTION: {retention_rate*100:.2f}%")
        
        return {
            'mrr': mrr,
            'clv': clv,
            'cac': cac,
            'clv_cac_ratio': clv_cac_ratio,
            'churn_rate': churn_rate,
            'retention_rate': retention_rate
        }
    
    def generate_visualizations(self):
        """Generate visualizations"""
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Revenue by Category
        category_revenue = self.transactions.groupby('product_category')['final_amount'].sum()
        axes[0, 0].barh(category_revenue.index, category_revenue.values, color='steelblue')
        axes[0, 0].set_xlabel('Revenue ($)')
        axes[0, 0].set_title('Revenue by Product Category')
        
        # 2. Monthly Revenue Trend
        self.transactions['month'] = self.transactions['transaction_date'].dt.to_period('M')
        monthly_revenue = self.transactions.groupby('month')['final_amount'].sum()
        axes[0, 1].plot(range(len(monthly_revenue)), monthly_revenue.values, marker='o', color='green')
        axes[0, 1].set_xticks(range(len(monthly_revenue)))
        axes[0, 1].set_xticklabels([str(m) for m in monthly_revenue.index], rotation=45)
        axes[0, 1].set_ylabel('Revenue ($)')
        axes[0, 1].set_title('Monthly Revenue Trend')
        
        # 3. Customer Segment Distribution
        segment_counts = self.customers['segment'].value_counts()
        axes[1, 0].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
        axes[1, 0].set_title('Customer Segment Distribution')
        
        # 4. Churn by Segment
        churn_by_segment = self.customers.groupby('segment')['churned'].mean() * 100
        axes[1, 1].barh(churn_by_segment.index, churn_by_segment.values, color='coral')
        axes[1, 1].set_xlabel('Churn Rate (%)')
        axes[1, 1].set_title('Churn Rate by Segment')
        
        plt.tight_layout()
        plt.savefig('outputs/eda_visualizations.png', dpi=150)
        plt.close()
        
        print("\n✅ Visualizations saved to 'outputs/eda_visualizations.png'")
    
    def run_full_analysis(self):
        """Run complete EDA"""
        print("\n" + "=" * 60)
        print("STARTING EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        self.basic_statistics()
        self.revenue_analysis()
        self.customer_segmentation_analysis()
        self.churn_analysis()
        self.product_analysis()
        kpis = self.kpi_calculations()
        
        print("\n" + "=" * 60)
        print("EDA COMPLETE")
        print("=" * 60)
        
        return self.summary_stats, kpis

if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load data
    print("Loading data...")
    transactions = pd.read_csv('data/transactions.csv')
    customers = pd.read_csv('data/customers.csv')
    
    # Run analysis
    analyzer = EcommerceAnalyzer(transactions, customers)
    analyzer.run_full_analysis()

