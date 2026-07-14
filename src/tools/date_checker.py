"""Date checker tool for BVRITH College FAQ Chatbot.

Compares dates retrieved from the knowledge base against today's system date.
Returns whether each date is upcoming, already passed, or the number of days remaining.

The LLM retrieves actual dates from the knowledge base context, then calls
this tool for date comparison. The tool NEVER invents dates.
"""

import json
from datetime import datetime, date
from typing import List, Optional


DATE_CHECKER_SCHEMA = {
    "name": "date_checker",
    "description": (
        "Check whether academic dates, deadlines, or events are upcoming or already passed. "
        "Use this when a user asks about admission deadlines, exam dates, event schedules, "
        "or whether a specific date has passed. The LLM must first retrieve actual dates "
        "from the knowledge base context, then pass them here for comparison with today's date."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "dates": {
                "type": "array",
                "description": "List of date entries to check, each with a label and date string",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "description": "Name of the event/deadline, e.g. 'TS EAMCET Counselling'",
                        },
                        "date": {
                            "type": "string",
                            "description": "Date in YYYY-MM-DD or DD Month YYYY format, e.g. '2025-08-05' or '5 August 2025'",
                        },
                    },
                    "required": ["label", "date"],
                },
            },
        },
        "required": ["dates"],
    },
}

ACCEPTED_DATE_FORMATS = [
    "%Y-%m-%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
]


def _parse_date(date_str: str) -> Optional[date]:
    """Parse a date string using multiple accepted formats."""
    date_str = date_str.strip()
    for fmt in ACCEPTED_DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


def date_checker(dates: List[dict]) -> str:
    """Compare retrieved dates against today's system date.

    All dates MUST come from the retrieved knowledge base context.
    This tool only performs date comparison — it never invents dates.
    """
    today = date.today()
    results = []

    for entry in dates:
        label = entry.get("label", "Unknown")
        date_str = entry.get("date", "")

        if not date_str:
            results.append({
                "label": label,
                "status": "error",
                "message": "No date provided.",
            })
            continue

        parsed = _parse_date(date_str)
        if parsed is None:
            results.append({
                "label": label,
                "status": "error",
                "message": f"Could not parse date: '{date_str}'. Expected formats: YYYY-MM-DD or DD Month YYYY.",
            })
            continue

        delta = (parsed - today).days

        if delta > 0:
            status = "upcoming"
            detail = f"{delta} day{'s' if delta != 1 else ''} remaining"
        elif delta == 0:
            status = "today"
            detail = "This is today!"
        else:
            status = "already_passed"
            detail = f"Passed {abs(delta)} day{'s' if abs(delta) != 1 else ''} ago"

        results.append({
            "label": label,
            "date": parsed.isoformat(),
            "date_display": parsed.strftime("%d %B %Y"),
            "status": status,
            "detail": detail,
            "days_remaining": delta if delta > 0 else 0,
        })

    response = {
        "error": False,
        "checked_on": today.isoformat(),
        "checked_on_display": today.strftime("%d %B %Y"),
        "results": results,
    }

    return json.dumps(response, indent=2)
