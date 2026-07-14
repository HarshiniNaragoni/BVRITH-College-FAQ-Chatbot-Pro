"""Test tool registry."""

import sys
import io
import json
sys.path.insert(0, ".")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from src.tools.tool_registry import get_tool_descriptions, get_tool_schemas_for_llm, execute_tool

print("=== Tool Descriptions ===")
print(get_tool_descriptions())
print()

print("=== Tool Schemas for LLM ===")
schemas = get_tool_schemas_for_llm()
for s in schemas:
    name = s["function"]["name"]
    params = len(s["function"]["parameters"]["properties"])
    print(f"  {name}: {params} params")
print()

print("=== Execute via Registry ===")
r = execute_tool("fee_calculator", {"programme": "CSE", "annual_tuition_fee": 120000, "years": 4})
d = json.loads(r)
print(f"  Grand Total: Rs.{d['grand_total']}")

r = execute_tool("date_checker", {"dates": [{"label": "Admission", "date": "2025-08-05"}]})
d = json.loads(r)
print(f"  Admission status: {d['results'][0]['status']}")

r = execute_tool("unknown_tool", {})
d = json.loads(r)
print(f"  Unknown tool error: {d['message']}")

print("\nAll registry tests passed!")
