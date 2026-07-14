"""Test tool execution directly."""

import sys
import io
import json
sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.tools.fee_calculator import fee_calculator
from src.tools.date_checker import date_checker

print("="*60)
print("TEST: Fee Calculator")
print("="*60)

# Normal fee calculation
result = fee_calculator(
    programme="B.Tech CSE",
    annual_tuition_fee=120000,
    years=4,
    scholarship_percent=25,
    hostel_fee_annual=60000,
    mess_fee_annual=48000,
)
data = json.loads(result)
print(f"Programme: {data['programme']}")
print(f"Tuition/year: Rs.{data['tuition']['annual']}")
print(f"Total tuition: Rs.{data['tuition']['total']}")
print(f"Scholarship: {data['scholarship']['percent']}% = Rs.{data['scholarship']['amount_saved']}")
print(f"After discount: Rs.{data['tuition_after_discount']}")
print(f"Hostel total: Rs.{data['hostel_total']}")
print(f"Mess total: Rs.{data['mess_total']}")
print(f"GRAND TOTAL: Rs.{data['grand_total']}")
print()

# Validation: negative fee
print("--- Validation: negative fee ---")
result = fee_calculator(programme="CSE", annual_tuition_fee=-5000)
data = json.loads(result)
print(f"Error: {data['error']} | Message: {data['message']}")
print()

# Validation: invalid scholarship
print("--- Validation: scholarship > 100 ---")
result = fee_calculator(programme="CSE", annual_tuition_fee=120000, scholarship_percent=150)
data = json.loads(result)
print(f"Error: {data['error']} | Message: {data['message']}")
print()

# Validation: invalid years
print("--- Validation: years = 0 ---")
result = fee_calculator(programme="CSE", annual_tuition_fee=120000, years=0)
data = json.loads(result)
print(f"Error: {data['error']} | Message: {data['message']}")
print()

print("="*60)
print("TEST: Date Checker")
print("="*60)

result = date_checker(dates=[
    {"label": "TS EAMCET Counselling", "date": "2025-08-05"},
    {"label": "Management Quota Deadline", "date": "15 August 2025"},
    {"label": "Classes Commence", "date": "19 August 2025"},
    {"label": "Republic Day", "date": "2025-01-26"},
])
data = json.loads(result)
print(f"Checked on: {data['checked_on_display']}")
for r in data["results"]:
    print(f"  {r['label']}: {r['status']} — {r['detail']}")
print()

# Validation: invalid date format
print("--- Validation: invalid date ---")
result = date_checker(dates=[{"label": "Bad Date", "date": "not-a-date"}])
data = json.loads(result)
for r in data["results"]:
    print(f"  {r['label']}: {r['status']} — {r['message']}")
print()

print("All tool tests complete!")
