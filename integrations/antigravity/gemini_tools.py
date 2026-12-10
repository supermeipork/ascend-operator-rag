"""Native Google GenAI / Gemini Function-Calling SDK Adapter for Ascend Operator Intelligence RAG.

Use this when calling Gemini models directly via `google-genai` Python SDK (e.g. evolutionary /
Best-of-N search loops on 910B4) without needing an MCP client layer.

Example:
    from google import genai
    from google.genai import types
    from integrations.antigravity.gemini_tools import get_gemini_tools, GeminiRAGToolbox

    toolbox = GeminiRAGToolbox(profile="extreme")  # 7 surgical first-principles tools (or "full" for 19)
    client = genai.Client()
    resp = client.models.generate_content(
        model="gemini-2.5-pro",
        contents="Optimize PadV3Grad case_17 (65us, 32MB RW, bank_conflict=0.35)",
        config=types.GenerateContentConfig(tools=[{"function_declarations": toolbox.declarations}]),
    )
    for fc in resp.function_calls or []:
        tool_result = toolbox.execute(fc.name, dict(fc.args))
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

RAG_SRC = Path(__file__).resolve().parents[2] / "src"
if str(RAG_SRC) not in sys.path:
    sys.path.insert(0, str(RAG_SRC))

from ascend_rag.config import load_config  # noqa: E402
from ascend_rag.mcp_server import call_tool, get_tools  # noqa: E402
from ascend_rag.service import AscendRAGService  # noqa: E402


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON Schema to Gemini FunctionDeclaration parameter schema (clean subset)."""
    out: dict[str, Any] = {}
    t = schema.get("type")
    if t:
        out["type"] = str(t).upper()
    if "description" in schema:
        out["description"] = schema["description"]
    if "enum" in schema:
        out["enum"] = list(schema["enum"])
    if "properties" in schema and isinstance(schema["properties"], dict):
        out["properties"] = {k: _to_gemini_schema(v) for k, v in schema["properties"].items()}
    if "required" in schema:
        out["required"] = list(schema["required"])
    if "items" in schema and isinstance(schema["items"], dict):
        out["items"] = _to_gemini_schema(schema["items"])
    return out


def get_gemini_function_declarations(profile: str = "extreme") -> list[dict[str, Any]]:
    """Return Gemini-compatible `function_declarations` list (`extreme`=7 surgical tools, `full`=19 tools)."""
    decls: list[dict[str, Any]] = []
    for tool in get_tools(profile):
        decls.append({
            "name": tool["name"],
            "description": tool["description"],
            "parameters": _to_gemini_schema(tool["inputSchema"]),
        })
    return decls


class GeminiRAGToolbox:
    """Stateful executor bridging Gemini Function Calling directly to AscendRAGService."""

    def __init__(self, *, profile: str = "extreme", config_path: str | None = None):
        self.profile = profile
        self.svc = AscendRAGService(load_config(config_path))
        self.declarations = get_gemini_function_declarations(profile)

    def execute(self, name: str, args: dict[str, Any] | None = None) -> str:
        """Execute a Gemini function_call and return token-efficient Markdown/JSON string."""
        return call_tool(self.svc, name, dict(args or {}))
