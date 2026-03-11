"""
Data Generator Module
Generates 50,000+ synthetic e-commerce transaction records
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_customer_data(num_customers=10000):
    """Generate synthetic customer data"""
    np.random.seed(42)
    random.seed(42)
    
    customer_ids = [f"CUST_{i:06d}" for i in range(1, num_customers + 1)]
    
    # Customer signup dates (2 years ago to 1 month ago)
    start_date = datetime.now() - timedelta(days=730)
    end_date = datetime.now() - timedelta(days=30)
    
    signup_dates = [
        start_date + timedelta(days=random.randint(0, (end_date - start_date).days))
        for _ in range(num_customers)
    ]
    
    # Customer segments
    segments = np.random.choice(
        ['New', 'Returning', 'Loyal', 'VIP', 'At-Risk', 'Churned'],
        size=num_customers,
        p=[0.2, 0.3, 0.25, 0.1, 0.1, 0.05]
    )
    
    # Age distribution
    ages = np.random.normal(35, 12, num_customers).astype(int)
    ages = np.clip(ages, 18, 70)
    
    # Gender
    genders = np.random.choice(['M', 'F', 'Other'], size=num_customers, p=[0.45, 0.45, 0.1])
    
    # Location
    locations = np.random.choice(
        ['New York', 'California', 'Texas', 'Florida', 'Illinois', 
         'Ohio', 'Georgia', 'North Carolina', 'Michigan', 'Washington'],
        size=num_customers
    )
    
    customers_df = pd.DataFrame({
        'customer_id': customer_ids,
        'signup_date': signup_dates,
        'age': ages,
        'gender': genders,
        'location': locations,
        'segment': segments
    })
    
    return customers_df

def generate_transaction_data(num_transactions=50000, customers_df=None):
    """Generate synthetic transaction data"""
    np.random.seed(42)
    random.seed(42)
    
    if customers_df is None:
        customers_df = generate_customer_data()
    
    customer_ids = customers_df['customer_id'].tolist()
    
    transaction_ids = [f"TXN_{i:07d}" for i in range(1, num_transactions + 1)]
    
    # Transaction dates (1 year of data)
    start_date = datetime.now() - timedelta(days=365)
    end_date = datetime.now()
    
    transaction_dates = [
        start_date + timedelta(days=random.randint(0, (end_date - start_date).days),
                              hours=random.randint(0, 23),
                              minutes=random.randint(0, 59))
        for _ in range(num_transactions)
    ]
    
    # Select random customers
    selected_customers = np.random.choice(customer_ids, size=num_transactions)
    
    # Product categories
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 
                  'Books', 'Toys', 'Beauty', 'Food', 'Automotive', 'Health']
    
    product_names = {
        'Electronics': ['Laptop', 'Smartphone', 'Tablet', 'Headphones', 'Camera'],
        'Clothing': ['T-Shirt', 'Jeans', 'Dress', 'Jacket', 'Shoes'],
        'Home & Garden': ['Furniture', 'Lamp', 'Plant Pot', 'Bed Sheet', 'Curtain'],
        'Sports': ['Running Shoes', 'Yoga Mat', 'Dumbbells', 'Bicycle', 'Tennis Racket'],
        'Books': ['Novel', 'Textbook', 'Magazine', 'Comic', 'Biography'],
        'Toys': ['Action Figure', 'Puzzle', 'Board Game', 'Doll', 'RC Car'],
        'Beauty': ['Moisturizer', 'Lipstick', 'Perfume', 'Shampoo', 'Face Mask'],
        'Food': ['Snacks', 'Beverages', 'Supplements', 'Coffee', 'Tea'],
        'Automotive': ['Car Parts', 'Oil Filter', 'Tire', 'Battery', 'Accessories'],
        'Health': ['Vitamins', 'First Aid', 'Bandages', 'Thermometer', 'Blood Pressure Monitor']
    }
    
    # Generate transactions
    transactions = []
    for i in range(num_transactions):
        category = random.choice(categories)
        product = random.choice(product_names[category])
        
        # Price based on category
        if category == 'Electronics':
            price = round(random.uniform(50, 2000), 2)
        elif category == 'Clothing':
            price = round(random.uniform(10, 200), 2)
        elif category == 'Home & Garden':
            price = round(random.uniform(20, 500), 2)
        elif category == 'Sports':
            price = round(random.uniform(15, 300), 2)
        elif category == 'Books':
            price = round(random.uniform(5, 50), 2)
        elif category == 'Toys':
            price = round(random.uniform(10, 100), 2)
        elif category == 'Beauty':
            price = round(random.uniform(5, 150), 2)
        elif category == 'Food':
            price = round(random.uniform(5, 80), 2)
        elif category == 'Automotive':
            price = round(random.uniform(20, 400), 2)
        else:
            price = round(random.uniform(10, 200), 2)
        
        quantity = random.randint(1, 5)
        discount = random.choice([0, 0, 0, 0, 0.05, 0.1, 0.15, 0.2])  # Some discounts
        
        final_amount = round(price * quantity * (1 - discount), 2)
        
        # Payment method - using indices to handle probabilities
        payment_idx = np.random.choice([0, 1, 2, 3, 4], p=[0.4, 0.3, 0.2, 0.05, 0.05])
        payment_methods = ['Credit Card', 'Debit Card', 'PayPal', 'Cash', 'Gift Card']
        payment_method = payment_methods[payment_idx]
        
        # Shipping type
        shipping_idx = np.random.choice([0, 1, 2, 3], p=[0.5, 0.25, 0.1, 0.15])
        shipping_types = ['Standard', 'Express', 'Next Day', 'Free']
        shipping_type = shipping_types[shipping_idx]
        
        # Order status - weighted random choice
        order_statuses = ['Completed', 'Pending', 'Cancelled', 'Refunded']
        order_probs = [0.85, 0.10, 0.03, 0.02]  # Completed is most common
        order_status = np.random.choice(order_statuses, p=order_probs)
        
        transactions.append({
            'transaction_id': transaction_ids[i],
            'customer_id': selected_customers[i],
            'transaction_date': transaction_dates[i],
            'product_category': category,
            'product_name': product,
            'quantity': quantity,
            'unit_price': price,
            'discount': discount,
            'final_amount': final_amount,
            'payment_method': payment_method,
            'shipping_type': shipping_type,
            'order_status': order_status
        })
    
    transactions_df = pd.DataFrame(transactions)
    transactions_df = transactions_df.sort_values('transaction_date').reset_index(drop=True)
    
    return transactions_df, customers_df

def add_churn_features(customers_df, transactions_df):
    """Add churn-related features to customer data"""
    
    # Get last transaction date for each customer
    last_txn_date = transactions_df.groupby('customer_id')['transaction_date'].max().reset_index()
    last_txn_date.columns = ['customer_id', 'last_transaction_date']
    
    # Calculate days since last purchase
    reference_date = datetime.now()
    last_txn_date['days_since_last_purchase'] = (
        reference_date - last_txn_date['last_transaction_date']
    ).dt.days
    
    # Merge with customers
    customers_enriched = customers_df.merge(last_txn_date, on='customer_id', how='left')
    
    # Calculate total transactions per customer
    txn_count = transactions_df.groupby('customer_id').size().reset_index(name='total_transactions')
    customers_enriched = customers_enriched.merge(txn_count, on='customer_id', how='left')
    
    # Calculate total spending
    total_spend = transactions_df.groupby('customer_id')['final_amount'].sum().reset_index()
    total_spend.columns = ['customer_id', 'total_spent']
    customers_enriched = customers_enriched.merge(total_spend, on='customer_id', how='left')
    
    # Calculate average order value
    avg_order_value = transactions_df.groupby('customer_id')['final_amount'].mean().reset_index()
    avg_order_value.columns = ['customer_id', 'avg_order_value']
    customers_enriched = customers_enriched.merge(avg_order_value, on='customer_id', how='left')
    
    # Fill NaN for customers with no transactions
    customers_enriched['total_transactions'] = customers_enriched['total_transactions'].fillna(0)
    customers_enriched['total_spent'] = customers_enriched['total_spent'].fillna(0)
    customers_enriched['avg_order_value'] = customers_enriched['avg_order_value'].fillna(0)
    customers_enriched['days_since_last_purchase'] = customers_enriched['days_since_last_purchase'].fillna(365)
    
    # Define churn (no purchase in last 90 days)
    customers_enriched['churned'] = (customers_enriched['days_since_last_purchase'] > 90).astype(int)
    
    return customers_enriched

def generate_all_data():
    """Generate complete dataset"""
    print("Generating customer data...")
    customers_df = generate_customer_data(10000)
    
    print("Generating transaction data (50,000+ records)...")
    transactions_df, customers_df = generate_transaction_data(50000, customers_df)
    
    print("Adding churn features...")
    customers_enriched = add_churn_features(customers_df, transactions_df)
    
    # Save to CSV
    print("Saving data to CSV files...")
    customers_enriched.to_csv('data/customers.csv', index=False)
    transactions_df.to_csv('data/transactions.csv', index=False)
    
    print(f"\nDataset Summary:")
    print(f"Total Customers: {len(customers_enriched)}")
    print(f"Total Transactions: {len(transactions_df)}")
    print(f"Churned Customers: {customers_enriched['churned'].sum()}")
    print(f"Churn Rate: {customers_enriched['churned'].mean()*100:.2f}%")
    
    return customers_enriched, transactions_df

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    generate_all_data()

