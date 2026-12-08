
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KB = ROOT / "knowledge_base"

products = pd.read_excel(DATA / "products.xlsx")
customers = pd.read_excel(DATA / "customers.xlsx")
orders = pd.read_excel(DATA / "orders.xlsx")
cart = pd.read_excel(DATA / "cart.xlsx")

# Validate record counts
assert len(products) == 100, "Invalid product count"
assert len(customers) == 50, "Invalid customer count"
assert len(orders) == 250, "Invalid order count"
assert len(cart) in (0, 50), "Unexpected initial cart count"

print("PASS: Dataset record counts")

# Validate unique identifiers
assert products["product_id"].is_unique
assert customers["customer_id"].is_unique
assert orders["order_id"].is_unique

print("PASS: Unique identifiers")

# Validate product catalogue
assert products["category"].nunique() == 10
assert (products.groupby("category").size() == 10).all()
assert (products["price"] > 0).all()
assert (products["stock"] >= 0).all()

print("PASS: Product catalogue and inventory")

# Validate relationships
product_ids = set(products["product_id"])
customer_ids = set(customers["customer_id"])

for name, df in [("orders", orders), ("cart", cart)]:
    assert df["product_id"].isin(product_ids).all()
    assert df["customer_id"].isin(customer_ids).all()
    assert (df["quantity"] > 0).all()
    assert (df["unit_price"] > 0).all()
    print(f"PASS: {name} relationships and quantities")

# Validate cart uniqueness
assert not cart.duplicated(
    subset=["customer_id", "product_id"]
).any()

print("PASS: No duplicate cart rows")

# Validate order amounts
assert (
    orders["quantity"] * orders["unit_price"]
    == orders["total_amount"]
).all()

print("PASS: Order amount calculations")

# Validate PONR
ponr_statuses = [
    "SHIPPED",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
]

assert (
    orders["status"].isin(ponr_statuses)
    == orders["ponr_reached"]
).all()

print("PASS: PONR business rules")

# Validate FAQ documents
faq_files = list((KB / "products").glob("*.md"))
guide_files = list((KB / "buying_guides").glob("*.md"))
policy_files = list((KB / "policies").glob("*.md"))

assert len(faq_files) == 100
assert len(guide_files) == 10
assert len(policy_files) == 10

assert {f.stem for f in faq_files} == product_ids

qa_count = sum(
    f.read_text(encoding="utf-8").count("## Q")
    for f in faq_files
)

assert qa_count == 1000

print("PASS: 100 product FAQ documents")
print("PASS: 1000 FAQ questions")
print("PASS: 10 buying guides")
print("PASS: 10 support policies")

print("\nSUCCESS: ALL DATA VALIDATION CHECKS PASSED")
