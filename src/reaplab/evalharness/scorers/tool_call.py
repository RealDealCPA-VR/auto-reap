"""Tool-call validity scorer for agentic traces (PRD FR-3.2, min_tool_call_validity gate).

Scoring:
  1.0 / passed .... a call names the expected tool (or any listed tool when no
                    expected_tool is set) with schema-valid arguments
  0.5 / failed .... schema-valid call to the WRONG tool (validity survives; the
                    tool_call_validity gate still counts it via detail["schema_valid"])
  0.0 / failed .... no call, unknown tool, or arguments that fail the tool's schema

detail always carries {"schema_valid": bool} — evaluate.py aggregates that flag into
the summary's tool_call_validity, independent of pass/fail.
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema

from reaplab.core.providers import extract_json
from reaplab.core.records import EvalRecord

# ---------------------------------------------------------------------------
# helpers shared with MockRunner (which synthesizes valid calls from the same defs)
# ---------------------------------------------------------------------------


def tool_name(tool: dict[str, Any]) -> str | None:
    """Name of one tool definition; accepts OpenAI {"type","function":{...}} or flat dicts."""
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = fn.get("name")
    return name if isinstance(name, str) else None


def tool_parameters(tool: dict[str, Any]) -> dict[str, Any]:
    """JSON schema of one tool's arguments (empty object schema when unspecified)."""
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    params = fn.get("parameters") or fn.get("input_schema")
    return params if isinstance(params, dict) else {"type": "object"}


def find_tool(tools: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for t in tools:
        if tool_name(t) == name:
            return t
    return None


def synth_args(schema: dict[str, Any]) -> Any:
    """Deterministically synthesize a value satisfying a (simple) JSON schema.

    Covers the subset domain packs realistically use: object/properties/required,
    string (+enum/const/length), number/integer (+bounds), boolean, array, null.
    Used by MockRunner to emit schema-valid tool calls without a real model.
    """
    if "const" in schema:
        return schema["const"]
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    t = schema.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        t = non_null[0] if non_null else (t[0] if t else None)
    if t == "object" or (t is None and "properties" in schema):
        props: dict[str, Any] = schema.get("properties") or {}
        required = schema.get("required") or list(props.keys())
        return {k: synth_args(props.get(k, {})) for k in required}
    if t == "string":
        s = "sample"
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(s) < min_len:
            s = s + ("x" * (min_len - len(s)))
        if isinstance(max_len, int) and len(s) > max_len:
            s = s[:max_len]
        return s
    if t == "number":
        val = 1.0
        if "minimum" in schema and val < float(schema["minimum"]):
            val = float(schema["minimum"])
        if "exclusiveMinimum" in schema and val <= float(schema["exclusiveMinimum"]):
            val = float(schema["exclusiveMinimum"]) + 1.0
        if "maximum" in schema and val > float(schema["maximum"]):
            val = float(schema["maximum"])
        if "exclusiveMaximum" in schema and val >= float(schema["exclusiveMaximum"]):
            val = float(schema["exclusiveMaximum"]) - 1.0
        return val
    if t == "integer":
        val_i = 1
        if "minimum" in schema and val_i < int(schema["minimum"]):
            val_i = int(schema["minimum"])
        if "exclusiveMinimum" in schema and val_i <= int(schema["exclusiveMinimum"]):
            val_i = int(schema["exclusiveMinimum"]) + 1
        if "maximum" in schema and val_i > int(schema["maximum"]):
            val_i = int(schema["maximum"])
        if "exclusiveMaximum" in schema and val_i >= int(schema["exclusiveMaximum"]):
            val_i = int(schema["exclusiveMaximum"]) - 1
        return val_i
    if t == "boolean":
        return True
    if t == "array":
        items = schema.get("items")
        n = int(schema.get("minItems") or 1)
        return [synth_args(items) for _ in range(n)] if isinstance(items, dict) else []
    if t == "null":
        return None
    return "sample"


def _parse_call_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {"name": name, "arguments": {}}
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            return {"name": name, "arguments": None, "parse_error": str(e)}
        return {"name": name, "arguments": args}
    return {"name": name, "arguments": raw_args}


def normalize_tool_calls(response: Any) -> list[dict[str, Any]]:
    """Extract calls as [{"name": str, "arguments": Any}] from a RunnerResponse.

    Prefers response.tool_calls (OpenAI shape, arguments possibly a JSON string);
    falls back to parsing the text for {"name": ..., "arguments": {...}},
    OpenAI {"function": {...}}, or {"tool_calls": [...]} (single call or list).
    Malformed JSON string arguments are flagged with ``parse_error`` rather than
    silently coerced to ``{}``.
    """
    out: list[dict[str, Any]] = []
    raw_calls = getattr(response, "tool_calls", None)
    if raw_calls:
        for c in raw_calls:
            parsed = _parse_call_entry(c)
            if parsed is not None:
                out.append(parsed)
        return out
    try:
        obj = extract_json(getattr(response, "text", "") or "")
    except ValueError:
        return []
    if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list):
        candidates = obj["tool_calls"]
    elif isinstance(obj, list):
        candidates = obj
    else:
        candidates = [obj]
    for c in candidates:
        parsed = _parse_call_entry(c)
        if parsed is not None:
            out.append(parsed)
    return out


# ---------------------------------------------------------------------------
# scorer
# ---------------------------------------------------------------------------


class ToolCallScorer:
    name = "tool_call"

    def score(self, item: EvalRecord, response: Any) -> tuple[float, bool, dict[str, Any]]:
        if not item.tools:
            return 0.0, False, {
                "error": f"eval item {item.id!r} has task_type=tool_call but no tools; "
                "fix the eval dataset (attach the OpenAI-format tool definitions)."
            }
        calls = normalize_tool_calls(response)
        if not calls:
            return 0.0, False, {"schema_valid": False, "error": "no tool call found in response"}

        # Only calls to KNOWN tools produce a real verdict; the unknown-tool detail is a
        # fallback used when no call named a listed tool. Reporting "unknown tool" for a
        # known tool whose ARGUMENTS failed validation would send the user hunting for a
        # naming bug that does not exist.
        best: tuple[float, bool, dict[str, Any]] | None = None
        for call in calls:
            tool = find_tool(item.tools, call["name"])
            if tool is None:
                continue
            if call.get("parse_error"):
                valid = False
                err = (
                    f"arguments for tool {call['name']!r} are not valid JSON: {call['parse_error']}"
                )[:300]
            else:
                args = call["arguments"] if call["arguments"] is not None else {}
                try:
                    jsonschema.validate(args, tool_parameters(tool))
                    valid = True
                    err = None
                except jsonschema.ValidationError as e:
                    valid = False
                    err = (
                        f"arguments for tool {call['name']!r} failed its parameter schema: "
                        f"{str(e).splitlines()[0]}"
                    )[:300]
                except jsonschema.SchemaError as e:
                    valid = False
                    err = f"tool {call['name']!r} has an invalid parameter schema: {e}".replace("\n", " ")[:300]
            correct_tool = item.expected_tool is None or call["name"] == item.expected_tool
            detail: dict[str, Any] = {"schema_valid": valid, "called_tool": call["name"],
                                      "expected_tool": item.expected_tool}
            if err:
                detail["error"] = err
                detail["args_invalid"] = True
            if valid and correct_tool:
                return 1.0, True, detail
            candidate = (0.5, False, detail) if valid else (0.0, False, detail)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is not None:
            return best

        known = ", ".join(sorted(n for n in (tool_name(t) for t in item.tools) if n))
        return 0.0, False, {
            "schema_valid": False,
            "called_tool": calls[0]["name"],
            "expected_tool": item.expected_tool,
            "error": f"unknown tool {calls[0]['name']!r}; item {item.id!r} lists: {known}",
        }
