"""
RFM Segmentation Module
Performs RFM (Recency, Frequency, Monetary) analysis for customer segmentation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class RFMSegmentation:
    """RFM Segmentation for Customer categorization"""
    
    def __init__(self, transactions_df, reference_date=None):
        self.transactions = transactions_df
        self.reference_date = reference_date if reference_date else datetime.now()
        self.rfm_df = None
        self.segment_labels = {
            'Champions': 'Best customers - Buy recently, frequently, and spend the most',
            'Loyal Customers': 'Consistent buyers with good frequency',
            'Potential Loyalists': 'Recent customers with potential for loyalty',
            'New Customers': 'Recent customers, need nurturing',
            'Promising': 'Recent customers but need engagement',
            'Need Attention': 'Average customers, may churn soon',
            'About to Sleep': 'Below average recency and frequency',
            'At Risk': 'Inactive customers, need re-engagement',
            'Cant Lose Them': 'High-value but very inactive',
            'Lost': 'Inactive customers, unlikely to return'
        }
    
    def calculate_rfm(self):
        """Calculate RFM metrics for each customer"""
        print("Calculating RFM metrics...")
        
        # Convert transaction_date to datetime
        self.transactions['transaction_date'] = pd.to_datetime(self.transactions['transaction_date'])
        
        # Filter only completed transactions
        completed_txns = self.transactions[self.transactions['order_status'] == 'Completed'].copy()
        
        # Calculate RFM metrics
        rfm = completed_txns.groupby('customer_id').agg({
            'transaction_date': lambda x: (self.reference_date - x.max()).days,  # Recency
            'transaction_id': 'count',  # Frequency
            'final_amount': 'sum'  # Monetary
        }).reset_index()
        
        rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
        
        self.rfm_df = rfm
        print(f"  RFM calculated for {len(rfm)} customers")
        
        return rfm
    
    def create_rfm_scores(self):
        """Create RFM scores using quintiles"""
        if self.rfm_df is None:
            self.calculate_rfm()
        
        print("\nCreating RFM scores (1-5 scale)...")
        
        # Create quintile scores (1-5)
        # For recency: lower is better (more recent), so we invert
        self.rfm_df['R_Score'] = pd.qcut(
            self.rfm_df['recency'], 
            q=5, 
            labels=[5, 4, 3, 2, 1],
            duplicates='drop'
        ).astype(int)
        
        # For frequency and monetary: higher is better
        self.rfm_df['F_Score'] = pd.qcut(
            self.rfm_df['frequency'].rank(method='first'),
            q=5,
            labels=[1, 2, 3, 4, 5],
            duplicates='drop'
        ).astype(int)
        
        self.rfm_df['M_Score'] = pd.qcut(
            self.rfm_df['monetary'].rank(method='first'),
            q=5,
            labels=[1, 2, 3, 4, 5],
            duplicates='drop'
        ).astype(int)
        
        # Calculate combined RFM Score
        self.rfm_df['RFM_Score'] = (
            self.rfm_df['R_Score'] + 
            self.rfm_df['F_Score'] + 
            self.rfm_df['M_Score']
        )
        
        print(f"  RFM Score range: {self.rfm_df['RFM_Score'].min()} - {self.rfm_df['RFM_Score'].max()}")
        
        return self.rfm_df
    
    def segment_customers(self):
        """Segment customers based on RFM scores"""
        if self.rfm_df is None:
            self.create_rfm_scores()
        
        print("\nSegmenting customers...")
        
        def get_segment(row):
            r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
            rfm = row['RFM_Score']
            
            # Champions: Best customers
            if r >= 4 and f >= 4 and m >= 4:
                return 'Champions'
            elif r >= 3 and f >= 3 and m >= 3:
                return 'Loyal Customers'
            elif r >= 4 and f >= 1 and m >= 1:
                return 'Potential Loyalists'
            elif r >= 4 and f <= 2 and m <= 2:
                return 'New Customers'
            elif r >= 3 and f <= 2 and m <= 2:
                return 'Promising'
            elif r >= 2 and f >= 2 and m >= 2:
                return 'Need Attention'
            elif r <= 2 and f >= 3 and m >= 3:
                return 'At Risk'
            elif r <= 2 and f >= 2 and m >= 2:
                return 'Cant Lose Them'
            else:
                return 'Lost'
        
        self.rfm_df['Segment'] = self.rfm_df.apply(get_segment, axis=1)
        
        # Print segment distribution
        print("\n📊 CUSTOMER SEGMENTS:")
        print("-" * 60)
        
        segment_counts = self.rfm_df['Segment'].value_counts()
        
        for segment in ['Champions', 'Loyal Customers', 'Potential Loyalists', 
                       'New Customers', 'Promising', 'Need Attention', 
                       'At Risk', 'Cant Lose Them', 'Lost']:
            count = segment_counts.get(segment, 0)
            pct = count / len(self.rfm_df) * 100
            print(f"  {segment:20s}: {count:>6,} ({pct:>5.1f}%)")
        
        return self.rfm_df
    
    def analyze_segments(self):
        """Analyze each segment's characteristics"""
        if 'Segment' not in self.rfm_df.columns:
            self.segment_customers()
        
        print("\n" + "=" * 60)
        print("SEGMENT ANALYSIS")
        print("=" * 60)
        
        # Calculate segment statistics
        segment_stats = self.rfm_df.groupby('Segment').agg({
            'recency': 'mean',
            'frequency': 'mean',
            'monetary': ['mean', 'sum', 'count'],
            'RFM_Score': 'mean'
        }).round(2)
        
        segment_stats.columns = ['Avg Recency (days)', 'Avg Frequency', 
                                  'Avg Monetary', 'Total Revenue', 
                                  'Customer Count', 'Avg RFM Score']
        
        print("\n📈 SEGMENT STATISTICS:")
        print("-" * 80)
        
        for segment in ['Champions', 'Loyal Customers', 'Potential Loyalists', 
                       'New Customers', 'Promising', 'Need Attention', 
                       'At Risk', 'Cant Lose Them', 'Lost']:
            if segment in segment_stats.index:
                stats = segment_stats.loc[segment]
                print(f"\n🎯 {segment}:")
                print(f"   Customers: {int(stats['Customer Count']):,}")
                print(f"   Avg Recency: {stats['Avg Recency (days)']:.1f} days")
                print(f"   Avg Frequency: {stats['Avg Frequency']:.1f} orders")
                print(f"   Avg Spending: ${stats['Avg Monetary']:,.2f}")
                print(f"   Total Revenue: ${stats['Total Revenue']:,.2f}")
                print(f"   Description: {self.segment_labels.get(segment, 'N/A')}")
        
        return segment_stats
    
    def get_marketing_recommendations(self):
        """Generate marketing strategy recommendations for each segment"""
        print("\n" + "=" * 60)
        print("MARKETING STRATEGY RECOMMENDATIONS")
        print("=" * 60)
        
        recommendations = {
            'Champions': [
                "🎁 Reward with exclusive deals and early access",
                "⭐ Create VIP loyalty program with premium benefits",
                "📣 Leverage as brand ambassadors for referrals",
                "🛒 Offer personalized product recommendations"
            ],
            'Loyal Customers': [
                "💝 Send personalized thank-you messages",
                "🔄 Encourage repeat purchases with loyalty points",
                "📧 Share exclusive member-only deals",
                "📱 Engage through mobile app notifications"
            ],
            'Potential Loyalists': [
                "📧 Send welcome series with product suggestions",
                "🎯 Offer first purchase incentives",
                "📚 Provide educational content about products",
                "👥 Encourage social proof and reviews"
            ],
            'New Customers': [
                "👋 Personalized welcome email series",
                "🎁 First purchase discount code",
                "📖 Guide them through product catalog",
                "❓ Provide excellent customer support"
            ],
            'Promising': [
                "📱 Increase engagement through retargeting",
                "🎁 Offer time-limited special deals",
                "📧 Send product recommendations based on browsing",
                "📅 Create urgency with countdown timers"
            ],
            'Need Attention': [
                "⚠️ Send re-engagement campaigns",
                "🎁 Offer special comeback discounts",
                "📧 Survey to understand concerns",
                "🔄 Highlight new arrivals and improvements"
            ],
            'About to Sleep': [
                "😴 Win-back email campaigns",
                "🎁 Deep discount offers",
                "📧 Highlight benefits they might be missing",
                "🔄 Limited-time free shipping offers"
            ],
            'At Risk': [
                "🚨 Urgent win-back campaigns",
                "💔 Send personalized apologies if issues",
                "🎁 Aggressive discount offers",
                "📞 Consider direct phone outreach"
            ],
            'Cant Lose Them': [
                "🔴 Immediate personalized outreach",
                "🎁 Special VIP recovery offers",
                "📞 Direct contact from management",
                "💎 Exclusive deals to win back"
            ],
            'Lost': [
                "❌ Accept churn but maintain brand awareness",
                "📧 Occasional brand update emails",
                "👋 Leave door open for future return",
                "📊 Monitor for reactivation opportunities"
            ]
        }
        
        for segment, recs in recommendations.items():
            count = len(self.rfm_df[self.rfm_df['Segment'] == segment])
            if count > 0:
                print(f"\n🎯 {segment} ({count:,} customers):")
                for rec in recs:
                    print(f"   {rec}")
        
        return recommendations
    
    def calculate_segment_value(self):
        """Calculate value of each segment"""
        print("\n" + "=" * 60)
        print("SEGMENT VALUE ANALYSIS")
        print("=" * 60)
        
        segment_value = self.rfm_df.groupby('Segment').agg({
            'monetary': ['sum', 'mean', 'count']
        }).round(2)
        
        segment_value.columns = ['Total Revenue', 'Avg Revenue per Customer', 'Customer Count']
        segment_value['Revenue %'] = (segment_value['Total Revenue'] / 
                                       segment_value['Total Revenue'].sum() * 100).round(2)
        segment_value['Customer %'] = (segment_value['Customer Count'] / 
                                        segment_value['Customer Count'].sum() * 100).round(2)
        
        print("\n💰 SEGMENT VALUE BREAKDOWN:")
        print("-" * 80)
        print(f"{'Segment':<20} {'Customers':>10} {'Customer %':>12} {'Total Revenue':>15} {'Revenue %':>12}")
        print("-" * 80)
        
        for segment in segment_value.sort_values('Total Revenue', ascending=False).index:
            row = segment_value.loc[segment]
            print(f"{segment:<20} {int(row['Customer Count']):>10,} {row['Customer %']:>11.1f}% ${row['Total Revenue']:>14,.2f} {row['Revenue %']:>11.1f}%")
        
        return segment_value
    
    def export_rfm_data(self, filename='outputs/rfm_analysis.csv'):
        """Export RFM analysis to CSV"""
        import os
        os.makedirs('outputs', exist_ok=True)
        
        self.rfm_df.to_csv(filename, index=False)
        print(f"\n✅ RFM data exported to {filename}")
        
        return self.rfm_df
    
    def run_full_rfm_analysis(self):
        """Run complete RFM analysis"""
        print("\n" + "=" * 60)
        print("STARTING RFM SEGMENTATION ANALYSIS")
        print("=" * 60)
        
        self.calculate_rfm()
        self.create_rfm_scores()
        self.segment_customers()
        self.analyze_segments()
        segment_value = self.calculate_segment_value()
        self.get_marketing_recommendations()
        self.export_rfm_data()
        
        print("\n" + "=" * 60)
        print("RFM ANALYSIS COMPLETE")
        print("=" * 60)
        
        return self.rfm_df, segment_value

if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Load data
    print("Loading transaction data...")
    transactions = pd.read_csv('data/transactions.csv')
    
    # Run RFM analysis
    rfm_analyzer = RFMSegmentation(transactions)
    rfm_df, segment_value = rfm_analyzer.run_full_rfm_analysis()

