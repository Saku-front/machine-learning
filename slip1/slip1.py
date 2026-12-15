Slip1
Q1 Use Apriori algorithm on groceries dataset to find which items are brought together. Use min(slip22 Q1,slip26Q2)
Step 1: Install libraries
pip install pandas mlxtend
Step 2: Install code

# Q1. Apriori Algorithm on Groceries Dataset

# Step 1: Import libraries
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Step 2: Load dataset
df = pd.read_csv("Groceries_dataset.csv")

print("Groceries Dataset:")
print(df.head())

# Step 3: Create transaction basket
basket = df.groupby(
    ['Member_number', 'Date', 'itemDescription']
).size().unstack(fill_value=0)

basket = (basket > 0).astype(int)

print("\nTransaction Basket:")
print(basket.head())

# Step 4: Apply Apriori algorithm
frequent_items = apriori(
    basket,
    min_support=0.01,
    use_colnames=True
)

print("\nFrequent Itemsets:")
print(frequent_items)

# Step 5: Generate association rules
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.2
)

# Step 6: Display items bought together
print("\nItems Bought Together:")
print(rules[
    ['antecedents', 'consequents',
     'support', 'confidence', 'lift']
])

# Step 7: Display top 10 combinations
print("\nTop 10 Combinations:")
print(rules.sort_values(
    by='lift',
    ascending=False
).head(10))

# Step 8: Display total records
print("\nTotal Transactions:", len(basket))
print("Total Frequent Itemsets:", len(frequent_items))
print("Total Association Rules:", len(rules))
