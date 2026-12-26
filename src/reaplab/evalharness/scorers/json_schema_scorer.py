"""JSON-schema scorer for structured-extraction tasks (PRD FR-3.2).

Scoring ladder:
  invalid / unparseable ............ 0.0, failed
  schema-valid, gold mismatch ...... 0.5, failed  (validity alone is half credit)
  schema-valid, gold UNPARSEABLE ... 0.5, failed  (detail flags "gold_unparseable":
                                     the item's gold is broken, so the response cannot
                                     earn full credit against it — the bad data must
                                     show up in the report, not vanish into a 1.0)
  schema-valid + gold match ........ 1.0, passed
  schema-valid, no gold ............ 1.0, passed  (detail flags "no_gold")

Gold comparison is structural equality on the schema's *required* fields only —
optional fields may legitimately vary.
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema

from reaplab.core.providers import extract_json
from reaplab.core.records import EvalRecord


class JsonSchemaScorer:
    name = "json_schema"

    def score(self, item: EvalRecord, response: Any) -> tuple[float, bool, dict[str, Any]]:
        if not item.json_schema:
            return 0.0, False, {
                "error": f"eval item {item.id!r} has task_type=json_schema but no json_schema; "
                "fix the eval dataset (add the schema the response must satisfy)."
            }
        try:
            obj = extract_json(response.text)
        except ValueError:
            return 0.0, False, {"schema_valid": False, "error": "no JSON found in response"}
        try:
            jsonschema.validate(obj, item.json_schema)
        except jsonschema.ValidationError as e:
            return 0.0, False, {"schema_valid": False, "error": str(e).splitlines()[0][:300]}
        except jsonschema.SchemaError as e:
            return 0.0, False, {
                "error": f"item {item.id!r} carries an invalid JSON schema: {e}".replace("\n", " ")[:300]
            }

        gold_obj: Any = None
        if item.gold is not None:
            try:
                gold_obj = json.loads(item.gold)
            except json.JSONDecodeError:
                # Bad gold DATA, not a bad response: awarding full credit here would
                # hide a broken eval item behind a perfect score. Half credit (validity
                # only, same tier as a gold mismatch) keeps the item visible.
                return 0.5, False, {
                    "schema_valid": True,
                    "gold_unparseable": True,
                    "error": f"eval item {item.id!r} has a gold value that is not valid JSON "
                             f"({item.gold[:80]!r}); scored on schema validity only. Fix the "
                             "eval dataset (gold for json_schema items must be a JSON document).",
                }
        if gold_obj is None:
            return 1.0, True, {"schema_valid": True, "no_gold": True}

        if not isinstance(gold_obj, dict):
            if obj == gold_obj:
                return 1.0, True, {"schema_valid": True, "gold_match": True}
            return 0.5, False, {"schema_valid": True, "gold_match": False}

        required = list(item.json_schema.get("required", []))
        if not required:
            required = list(gold_obj.keys())
        mismatched = [
            k for k in required
            if not isinstance(obj, dict) or obj.get(k) != gold_obj.get(k)
        ]
        if not mismatched:
            return 1.0, True, {"schema_valid": True, "gold_match": True}
        return 0.5, False, {"schema_valid": True, "gold_match": False, "mismatched_fields": mismatched}
