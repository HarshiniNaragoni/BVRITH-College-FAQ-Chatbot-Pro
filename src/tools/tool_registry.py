"""Central tool registry for BVRITH College FAQ Chatbot function calling.

Maintains JSON schemas for all available tools, provides execution routing,
and generates tool descriptions for the LLM prompt.
"""

import json
from typing import Any, Dict, List, Optional

from src.tools.fee_calculator import fee_calculator, FEE_CALCULATOR_SCHEMA
from src.tools.date_checker import date_checker, DATE_CHECKER_SCHEMA
from src.logger import logger


# Master registry of all tools
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    FEE_CALCULATOR_SCHEMA,
    DATE_CHECKER_SCHEMA,
]

# Map tool names to their implementation functions
_TOOL_EXECUTORS: Dict[str, callable] = {
    "fee_calculator": fee_calculator,
    "date_checker": date_checker,
}


def get_tool_descriptions() -> str:
    """Return formatted tool descriptions for inclusion in the LLM prompt."""
    lines = []
    for tool in TOOL_SCHEMAS:
        lines.append(f"- {tool['name']}: {tool['description']}")
    return "\n".join(lines)


def get_tool_schemas_for_llm() -> List[Dict[str, Any]]:
    """Return tool schemas formatted for OpenAI function calling."""
    schemas = []
    for tool in TOOL_SCHEMAS:
        schemas.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        })
    return schemas


def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Execute a registered tool by name with the given arguments.

    Returns a JSON string with the result or an error message.
    """
    executor = _TOOL_EXECUTORS.get(tool_name)
    if executor is None:
        logger.warning(f"Unknown tool requested: {tool_name}")
        return json.dumps({
            "error": True,
            "message": f"Unknown tool: '{tool_name}'. Available tools: {list(_TOOL_EXECUTORS.keys())}",
        })

    try:
        logger.info(f"Executing tool: {tool_name} with args: {json.dumps(arguments, default=str)[:200]}")
        result = executor(**arguments)
        logger.info(f"Tool {tool_name} executed successfully")
        return result
    except TypeError as e:
        logger.error(f"Tool argument error for {tool_name}: {e}")
        return json.dumps({
            "error": True,
            "message": f"Invalid arguments for {tool_name}: {str(e)}",
        })
    except Exception as e:
        logger.error(f"Tool execution error for {tool_name}: {e}")
        return json.dumps({
            "error": True,
            "message": f"Error executing {tool_name}: {str(e)}",
        })
