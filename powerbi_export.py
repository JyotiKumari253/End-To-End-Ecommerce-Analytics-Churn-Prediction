"""
PowerBI Data Export Module
Exports data in formats suitable for PowerBI dashboard creation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class PowerBIExporter:
    """Export data for PowerBI dashboards"""
    
    def __init__(self, transactions_df, customers_df):
        self.transactions = transactions_df.copy()
        self.customers = customers_df.copy()
        
        # Convert dates
        self.transactions['transaction_date'] = pd.to_datetime(self.transactions['transaction_date'])
        self.customers['signup_date'] = pd.to_datetime(self.customers['signup_date'])
    
    def export_date_dimension(self):
        """Export date dimension table for time intelligence"""
        print("Creating Date Dimension table...")
        
        # Get date range from transactions
        min_date = self.transactions['transaction_date'].min()
        max_date = self.transactions['transaction_date'].max()
        
        date_range = pd.date_range(start=min_date, end=max_date, freq='D')
        
        date_dim = pd.DataFrame({
            'Date': date_range,
            'Year': date_range.year,
            'Quarter': date_range.quarter,
            'Month': date_range.month,
            'MonthName': date_range.strftime('%B'),
            'Week': date_range.isocalendar().week,
            'Day': date_range.day,
            'DayName': date_range.strftime('%A'),
            'DayOfWeek': date_range.dayofweek,
            'IsWeekend': date_range.dayofweek.isin([5, 6]).astype(int),
            'IsMonthStart': date_range.is_month_start.astype(int),
            'IsMonthEnd': date_range.is_month_end.astype(int)
        })
        
        date_dim['DateKey'] = date_dim['Date'].dt.strftime('%Y%m%d').astype(int)
        
        return date_dim
    
    def export_product_dimension(self):
        """Export product dimension table"""
        print("Creating Product Dimension table...")
        
        products = self.transactions.groupby(['product_category', 'product_name']).agg({
            'transaction_id': 'count',
            'final_amount': ['sum', 'mean'],
            'quantity': 'sum'
        }).reset_index()
        
        products.columns = ['Category', 'ProductName', 'TransactionCount', 
                           'TotalRevenue', 'AvgRevenue', 'TotalQuantity']
        
        products['ProductKey'] = range(1, len(products) + 1)
        
        return products
    
    def export_customer_dimension(self):
        """Export customer dimension table"""
        print("Creating Customer Dimension table...")
        
        customer_dim = self.customers[[
            'customer_id', 'age', 'gender', 'location', 'segment',
            'signup_date', 'total_transactions', 'total_spent',
            'avg_order_value', 'days_since_last_purchase', 'churned'
        ]].copy()
        
        # Add calculated fields
        customer_dim['CustomerKey'] = range(1, len(customer_dim) + 1)
        customer_dim['SignupYear'] = customer_dim['signup_date'].dt.year
        customer_dim['SignupMonth'] = customer_dim['signup_date'].dt.month
        customer_dim['TenureDays'] = (datetime.now() - customer_dim['signup_date']).dt.days
        customer_dim['TenureMonths'] = customer_dim['TenureDays'] / 30
        
        # Customer value categorization
        customer_dim['ValueCategory'] = pd.cut(
            customer_dim['total_spent'],
            bins=[0, 100, 500, 1000, 5000, float('inf')],
            labels=['Low', 'Medium', 'High', 'Very High', 'Premium']
        )
        
        # Risk categorization
        customer_dim['RiskCategory'] = pd.cut(
            customer_dim['days_since_last_purchase'],
            bins=[-1, 30, 60, 90, 180, float('inf')],
            labels=['Active', 'Recent', 'At Risk', 'High Risk', 'Lost']
        )
        
        return customer_dim
    
    def export_fact_transactions(self):
        """Export fact table for transactions"""
        print("Creating Fact Transaction table...")
        
        fact_txn = self.transactions[[
            'transaction_id', 'customer_id', 'transaction_date',
            'product_category', 'product_name', 'quantity', 'unit_price',
            'discount', 'final_amount', 'payment_method', 'shipping_type', 'order_status'
        ]].copy()
        
        # Add foreign keys
        fact_txn['DateKey'] = fact_txn['transaction_date'].dt.strftime('%Y%m%d').astype(int)
        
        # Map to customer key
        customer_map = self.customers[['customer_id']].copy()
        customer_map['CustomerKey'] = range(1, len(customer_map) + 1)
        fact_txn = fact_txn.merge(customer_map, on='customer_id', how='left')
        
        return fact_txn
    
    def export_monthly_metrics(self):
        """Export monthly aggregated metrics for MRR/CLV tracking"""
        print("Creating Monthly Metrics table...")
        
        # Monthly transaction metrics
        self.transactions['YearMonth'] = self.transactions['transaction_date'].dt.to_period('M')
        
        monthly_metrics = self.transactions.groupby('YearMonth').agg({
            'transaction_id': 'count',
            'customer_id': 'nunique',
            'final_amount': ['sum', 'mean'],
            'quantity': 'sum'
        }).reset_index()
        
        monthly_metrics.columns = ['YearMonth', 'TotalOrders', 'UniqueCustomers',
                                   'TotalRevenue', 'AvgOrderValue', 'TotalQuantity']
        
        monthly_metrics['MRR'] = monthly_metrics['TotalRevenue']
        monthly_metrics['AOV'] = monthly_metrics['AvgOrderValue']
        monthly_metrics['ARPU'] = monthly_metrics['TotalRevenue'] / monthly_metrics['UniqueCustomers']
        
        # Calculate month-over-month growth
        monthly_metrics['RevenueMoM'] = monthly_metrics['TotalRevenue'].pct_change() * 100
        monthly_metrics['OrdersMoM'] = monthly_metrics['TotalOrders'].pct_change() * 100
        monthly_metrics['CustomersMoM'] = monthly_metrics['UniqueCustomers'].pct_change() * 100
        
        monthly_metrics['YearMonth'] = monthly_metrics['YearMonth'].astype(str)
        
        return monthly_metrics
    
    def export_category_metrics(self):
        """Export product category metrics"""
        print("Creating Category Metrics table...")
        
        category_metrics = self.transactions.groupby('product_category').agg({
            'transaction_id': 'count',
            'customer_id': 'nunique',
            'final_amount': ['sum', 'mean'],
            'quantity': 'sum'
        }).reset_index()
        
        category_metrics.columns = ['Category', 'TotalOrders', 'UniqueCustomers',
                                   'TotalRevenue', 'AvgOrderValue', 'TotalQuantity']
        
        category_metrics['RevenuePercentage'] = (
            category_metrics['TotalRevenue'] / 
            category_metrics['TotalRevenue'].sum() * 100
        )
        
        return category_metrics
    
    def export_payment_metrics(self):
        """Export payment method metrics"""
        print("Creating Payment Metrics table...")
        
        payment_metrics = self.transactions.groupby('payment_method').agg({
            'transaction_id': 'count',
            'final_amount': ['sum', 'mean']
        }).reset_index()
        
        payment_metrics.columns = ['PaymentMethod', 'TotalOrders', 
                                   'TotalRevenue', 'AvgOrderValue']
        
        return payment_metrics
    
    def export_segment_metrics(self):
        """Export customer segment metrics"""
        print("Creating Segment Metrics table...")
        
        segment_metrics = self.customers.groupby('segment').agg({
            'customer_id': 'count',
            'total_spent': ['sum', 'mean'],
            'total_transactions': ['sum', 'mean'],
            'churned': 'sum'
        }).reset_index()
        
        segment_metrics.columns = ['Segment', 'CustomerCount', 'TotalRevenue', 
                                   'AvgRevenue', 'TotalTransactions', 'AvgTransactions',
                                   'ChurnedCustomers']
        
        segment_metrics['ChurnRate'] = (
            segment_metrics['ChurnedCustomers'] / 
            segment_metrics['CustomerCount'] * 100
        )
        
        segment_metrics['RevenuePercentage'] = (
            segment_metrics['TotalRevenue'] / 
            segment_metrics['TotalRevenue'].sum() * 100
        )
        
        return segment_metrics
    
    def export_geographic_metrics(self):
        """Export geographic metrics"""
        print("Creating Geographic Metrics table...")
        
        geo_metrics = self.customers.groupby('location').agg({
            'customer_id': 'count',
            'total_spent': ['sum', 'mean'],
            'churned': 'sum'
        }).reset_index()
        
        geo_metrics.columns = ['Location', 'CustomerCount', 'TotalRevenue',
                               'AvgRevenue', 'ChurnedCustomers']
        
        geo_metrics['ChurnRate'] = (
            geo_metrics['ChurnedCustomers'] / 
            geo_metrics['CustomerCount'] * 100
        )
        
        # Add state region mapping
        state_regions = {
            'New York': 'Northeast', 'California': 'West', 'Texas': 'South',
            'Florida': 'South', 'Illinois': 'Midwest', 'Ohio': 'Midwest',
            'Georgia': 'South', 'North Carolina': 'South', 'Michigan': 'Midwest',
            'Washington': 'West'
        }
        geo_metrics['Region'] = geo_metrics['Location'].map(state_regions)
        
        return geo_metrics
    
    def export_churn_fact(self):
        """Export churn fact table for analysis"""
        print("Creating Churn Fact table...")
        
        churn_fact = self.customers[[
            'customer_id', 'segment', 'location', 'age', 'gender',
            'total_transactions', 'total_spent', 'avg_order_value',
            'days_since_last_purchase', 'churned'
        ]].copy()
        
        # Add derived features
        churn_fact['TenureDays'] = (datetime.now() - self.customers['signup_date']).dt.days
        churn_fact['TransactionsPerMonth'] = (
            churn_fact['total_transactions'] / (churn_fact['TenureDays'] / 30 + 1)
        )
        churn_fact['SpendingPerMonth'] = (
            churn_fact['total_spent'] / (churn_fact['TenureDays'] / 30 + 1)
        )
        
        # Risk score (simplified)
        churn_fact['RiskScore'] = (
            churn_fact['days_since_last_purchase'] / 365 * 0.4 +
            (1 / (churn_fact['total_transactions'] + 1)) * 0.3 +
            (1 / (churn_fact['total_spent'] + 1)) * 0.3
        )
        
        return churn_fact
    
    def export_all(self, output_dir='powerbi_data'):
        """Export all PowerBI-ready datasets"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "=" * 60)
        print("EXPORTING DATA FOR POWERBI")
        print("=" * 60)
        
        # Date Dimension
        date_dim = self.export_date_dimension()
        date_dim.to_csv(f'{output_dir}/dim_date.csv', index=False)
        print(f"  ✅ dim_date.csv ({len(date_dim)} rows)")
        
        # Product Dimension
        product_dim = self.export_product_dimension()
        product_dim.to_csv(f'{output_dir}/dim_product.csv', index=False)
        print(f"  ✅ dim_product.csv ({len(product_dim)} rows)")
        
        # Customer Dimension
        customer_dim = self.export_customer_dimension()
        customer_dim.to_csv(f'{output_dir}/dim_customer.csv', index=False)
        print(f"  ✅ dim_customer.csv ({len(customer_dim)} rows)")
        
        # Fact Transactions
        fact_txn = self.export_fact_transactions()
        fact_txn.to_csv(f'{output_dir}/fact_transactions.csv', index=False)
        print(f"  ✅ fact_transactions.csv ({len(fact_txn)} rows)")
        
        # Monthly Metrics
        monthly_metrics = self.export_monthly_metrics()
        monthly_metrics.to_csv(f'{output_dir}/fact_monthly_metrics.csv', index=False)
        print(f"  ✅ fact_monthly_metrics.csv ({len(monthly_metrics)} rows)")
        
        # Category Metrics
        category_metrics = self.export_category_metrics()
        category_metrics.to_csv(f'{output_dir}/fact_category_metrics.csv', index=False)
        print(f"  ✅ fact_category_metrics.csv ({len(category_metrics)} rows)")
        
        # Payment Metrics
        payment_metrics = self.export_payment_metrics()
        payment_metrics.to_csv(f'{output_dir}/fact_payment_metrics.csv', index=False)
        print(f"  ✅ fact_payment_metrics.csv ({len(payment_metrics)} rows)")
        
        # Segment Metrics
        segment_metrics = self.export_segment_metrics()
        segment_metrics.to_csv(f'{output_dir}/fact_segment_metrics.csv', index=False)
        print(f"  ✅ fact_segment_metrics.csv ({len(segment_metrics)} rows)")
        
        # Geographic Metrics
        geo_metrics = self.export_geographic_metrics()
        geo_metrics.to_csv(f'{output_dir}/fact_geographic_metrics.csv', index=False)
        print(f"  ✅ fact_geographic_metrics.csv ({len(geo_metrics)} rows)")
        
        # Churn Fact
        churn_fact = self.export_churn_fact()
        churn_fact.to_csv(f'{output_dir}/fact_churn.csv', index=False)
        print(f"  ✅ fact_churn.csv ({len(churn_fact)} rows)")
        
        print("\n" + "=" * 60)
        print("POWERBI DATA EXPORT COMPLETE")
        print("=" * 60)
        print(f"\n📁 All files saved to: {output_dir}/")
        
        return {
            'dim_date': date_dim,
            'dim_product': product_dim,
            'dim_customer': customer_dim,
            'fact_transactions': fact_txn,
            'fact_monthly_metrics': monthly_metrics,
            'fact_category_metrics': category_metrics,
            'fact_payment_metrics': payment_metrics,
            'fact_segment_metrics': segment_metrics,
            'fact_geographic_metrics': geo_metrics,
            'fact_churn': churn_fact
        }

if __name__ == "__main__":
    import os
    os.makedirs('powerbi_data', exist_ok=True)
    
    # Load data
    print("Loading data...")
    transactions = pd.read_csv('data/transactions.csv')
    customers = pd.read_csv('data/customers.csv')
    
    # Export for PowerBI
    exporter = PowerBIExporter(transactions, customers)
    exporter.export_all('powerbi_data')

