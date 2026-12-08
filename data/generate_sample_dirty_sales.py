"""Deterministically builds data/sample_dirty_sales.csv (150 rows of messy retail data).
Injected defects: missing values, 8 exact + 4 near duplicates, currency strings ('₹12,500', 'Rs. 899', 'INR 1,200'),
'N/A' tokens, 4 date formats, case/whitespace inconsistencies, and 5 extreme numeric outliers.
Run:  python data/generate_sample_dirty_sales.py"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_BASE = 138
CATALOG = {"Electronics": [("Wireless Earbuds", 1999), ("Smartphone Case", 499), ("Power Bank", 1499), ("Smart Watch", 4999)],
           "Apparel": [("Cotton T-Shirt", 599), ("Denim Jeans", 1799), ("Running Shoes", 2999)],
           "Grocery": [("Basmati Rice 5kg", 749), ("Olive Oil 1L", 899), ("Green Tea Box", 349)],
           "Home & Kitchen": [("Mixer Grinder", 3499), ("Cookware Set", 2599), ("Water Bottle", 399)],
           "Beauty": [("Face Serum", 899), ("Shampoo 500ml", 449), ("Perfume 100ml", 1999)]}
NAMES = ["Aarav Sharma", "Priya Nair", "Rohan Gupta", "Ananya Iyer", "Vikram Singh", "Neha Verma", "Karan Mehta",
         "Sneha Reddy", "Arjun Patel", "Isha Kapoor", "Rahul Joshi", "Meera Das", "Sanjay Rao", "Pooja Bansal",
         "Aditya Menon", "Kavya Pillai", "Manish Tiwari", "Divya Chopra", "Nikhil Bose", "Tanvi Desai"]
CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune"]
PAY = ["UPI", "Credit Card", "Debit Card", "COD", "Net Banking"]


def money(x, style):
    s = f"{x:,.0f}"
    return {0: f"₹{s}", 1: f"Rs. {s}", 2: f"INR {s}", 3: f"{x:.0f}"}[style]


def fmt_date(d, style):
    return [d.strftime("%Y-%m-%d"), d.strftime("%d/%m/%Y"), d.strftime("%d %b %Y"), d.strftime("%d-%b-%Y")][style]


rows = []
for i in range(N_BASE):
    cat = rng.choice(list(CATALOG)); prod, price = CATALOG[cat][rng.integers(len(CATALOG[cat]))]
    price = int(price * rng.uniform(0.9, 1.1)); qty = int(rng.integers(1, 7)); disc = int(rng.choice([0, 5, 10, 15, 20]))
    date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 366)))
    rows.append({"Order ID": f"ORD-{10001 + i}", "Order Date": fmt_date(date, int(rng.choice(4, p=[.5, .25, .15, .1]))),
                 "Customer Name": rng.choice(NAMES), "City": rng.choice(CITIES), "Category": cat, "Product": prod,
                 "Quantity": qty, "Unit Price": money(price, int(rng.choice(4, p=[.5, .2, .15, .15]))),
                 "Discount %": disc, "Total Amount": money(round(price * qty * (1 - disc / 100)), int(rng.choice(4, p=[.5, .2, .15, .15]))),
                 "Payment Mode": rng.choice(PAY), "Rating": float(rng.integers(1, 6))})
df = pd.DataFrame(rows)

# --- extreme outliers (ground truth for the benchmark): rows 7, 31, 58, 90, 120
for r, q in zip((7, 31, 58), (9999, 5000, 800)):                         # data-entry blow-ups in Quantity (and Total)
    price = int(str(df.at[r, "Unit Price"]).replace("₹", "").replace("Rs.", "").replace("INR", "").replace(",", "").strip())
    df.at[r, "Quantity"] = q; df.at[r, "Total Amount"] = f"₹{price * q:,.0f}"
df.at[90, "Total Amount"] = "₹95,00,000"                                  # lakh-style typo
df.at[120, "Unit Price"] = "₹4,50,000"                                    # price typo

# --- missing values / tokens
def blank(col, k, value):
    for r in rng.choice(N_BASE, k, replace=False):
        if r not in (7, 31, 58, 90, 120):
            df.at[r, col] = value
blank("Quantity", 6, np.nan); blank("Discount %", 8, np.nan); blank("Rating", 10, np.nan)
blank("Customer Name", 5, ""); blank("City", 4, "N/A"); blank("Unit Price", 6, "N/A")
blank("Total Amount", 5, "N/A"); blank("Order Date", 4, "")
# --- case / whitespace inconsistencies
for r in rng.choice(N_BASE, 18, replace=False):
    df.at[r, "City"] = rng.choice([str(df.at[r, "City"]).lower(), f" {str(df.at[r, 'City']).upper()} ", f"{df.at[r, 'City']} "])
for r in rng.choice(N_BASE, 10, replace=False):
    df.at[r, "Payment Mode"] = rng.choice([str(df.at[r, "Payment Mode"]).lower(), f"{df.at[r, 'Payment Mode']} "])

# --- 8 exact + 4 near duplicates (copies of NON-outlier rows), inserted at random positions
safe = [i for i in range(N_BASE) if i not in (7, 31, 58, 90, 120)]
picks = rng.choice(safe, 12, replace=False)
dups = []
for k, r in enumerate(picks):
    row = df.loc[r].copy()
    if k >= 8:                                                              # near duplicate: formatting noise only
        row["Customer Name"] = str(row["Customer Name"]).upper() + " "
        row["City"] = f" {str(row['City']).strip().lower()}"
    dups.append(row)
out = pd.concat([df, pd.DataFrame(dups)], ignore_index=True)
order = list(range(N_BASE)); rng.shuffle(order)
# shuffle base rows, then insert each duplicate at a random position
final = out.iloc[:N_BASE].iloc[order].reset_index(drop=True)
for d in range(N_BASE, N_BASE + 12):
    pos = int(rng.integers(0, len(final)))
    final = pd.concat([final.iloc[:pos], out.iloc[[d]], final.iloc[pos:]], ignore_index=True)
assert len(final) == 150
final.to_csv(Path(__file__).with_name("sample_dirty_sales.csv"), index=False, encoding="utf-8")
print("rows:", len(final), "| outlier order ids:", [f"ORD-{10001 + r}" for r in (7, 31, 58, 90, 120)])
