"""Fee calculator tool for BVRITH College FAQ Chatbot.

Performs arithmetic on fee values RETRIEVED from the grounding document.
The LLM retrieves actual fees from the knowledge base context, then calls
this tool to compute totals, scholarship discounts, and combined costs.

The tool NEVER invents or hallucinates fee values.
"""

import json
from typing import Any, Dict, Optional


FEE_CALCULATOR_SCHEMA = {
    "name": "fee_calculator",
    "description": (
        "Calculate total education costs for BVRIT Hyderabad. Use this when a user "
        "asks about fees, tuition, costs, scholarship discounts, or total expenses. "
        "The LLM must first retrieve actual fee values from the knowledge base context, "
        "then pass them here for computation. Parameters annual_tuition_fee, and any "
        "optional fee fields must come from the retrieved context — never from memory."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "programme": {
                "type": "string",
                "description": "Programme name, e.g. 'B.Tech CSE', 'B.Tech ECE'",
            },
            "annual_tuition_fee": {
                "type": "number",
                "description": "Annual tuition fee in INR retrieved from the knowledge base",
            },
            "years": {
                "type": "integer",
                "description": "Duration of the programme in years (default: 4)",
                "default": 4,
            },
            "scholarship_percent": {
                "type": "number",
                "description": "Scholarship discount percentage (0-100). Applied as discount on tuition only.",
            },
            "hostel_fee_annual": {
                "type": "number",
                "description": "Annual hostel fee in INR (optional)",
            },
            "transport_fee_annual": {
                "type": "number",
                "description": "Annual transport/bus fee in INR (optional)",
            },
            "mess_fee_annual": {
                "type": "number",
                "description": "Annual mess/dining fee in INR (optional)",
            },
        },
        "required": ["programme", "annual_tuition_fee"],
    },
}


def fee_calculator(
    programme: str,
    annual_tuition_fee: float,
    years: int = 4,
    scholarship_percent: Optional[float] = None,
    hostel_fee_annual: Optional[float] = None,
    transport_fee_annual: Optional[float] = None,
    mess_fee_annual: Optional[float] = None,
) -> str:
    """Calculate total education cost breakdown.

    All fee values MUST come from the retrieved knowledge base context.
    This tool only performs arithmetic — it never invents values.
    """
    # --- Input validation ---
    if annual_tuition_fee < 0:
        return json.dumps({
            "error": True,
            "message": "Annual tuition fee cannot be negative. Please provide a valid fee from the knowledge base.",
        })

    if years <= 0:
        return json.dumps({
            "error": True,
            "message": "Programme duration must be at least 1 year.",
        })

    if years > 6:
        return json.dumps({
            "error": True,
            "message": "Programme duration cannot exceed 6 years. Please check the programme length.",
        })

    if scholarship_percent is not None:
        if scholarship_percent < 0 or scholarship_percent > 100:
            return json.dumps({
                "error": True,
                "message": "Scholarship percentage must be between 0 and 100.",
            })

    if hostel_fee_annual is not None and hostel_fee_annual < 0:
        return json.dumps({
            "error": True,
            "message": "Hostel fee cannot be negative.",
        })

    if transport_fee_annual is not None and transport_fee_annual < 0:
        return json.dumps({
            "error": True,
            "message": "Transport fee cannot be negative.",
        })

    if mess_fee_annual is not None and mess_fee_annual < 0:
        return json.dumps({
            "error": True,
            "message": "Mess fee cannot be negative.",
        })

    # --- Calculations ---
    total_tuition = annual_tuition_fee * years
    scholarship_amount = 0.0
    discounted_tuition = total_tuition

    if scholarship_percent and scholarship_percent > 0:
        scholarship_amount = total_tuition * (scholarship_percent / 100)
        discounted_tuition = total_tuition - scholarship_amount

    total_hostel = (hostel_fee_annual or 0) * years
    total_transport = (transport_fee_annual or 0) * years
    total_mess = (mess_fee_annual or 0) * years

    total_cost = discounted_tuition + total_hostel + total_transport + total_mess

    breakdown = {
        "error": False,
        "programme": programme,
        "duration_years": years,
        "tuition": {
            "annual": annual_tuition_fee,
            "total": total_tuition,
        },
        "scholarship": None,
        "tuition_after_discount": discounted_tuition,
        "hostel_total": total_hostel if hostel_fee_annual else None,
        "transport_total": total_transport if transport_fee_annual else None,
        "mess_total": total_mess if mess_fee_annual else None,
        "grand_total": total_cost,
        "currency": "INR",
    }

    if scholarship_percent and scholarship_percent > 0:
        breakdown["scholarship"] = {
            "percent": scholarship_percent,
            "amount_saved": scholarship_amount,
        }

    return json.dumps(breakdown, indent=2)
