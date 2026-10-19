"""Known deviations of the xdna device from PyTorch's own test expectations
(known_deviations.json), shared by the pytest plugin and the result summary."""
import json
import re
from pathlib import Path

RULES = json.loads((Path(__file__).with_name("known_deviations.json")).read_text())["rules"]


def _match(rule, name, message):
    if "tests" in rule and name not in rule["tests"]:
        return False
    if "match" in rule and not re.search(rule["match"], name):
        return False
    if "message" in rule and rule["message"] not in message:
        return False
    if any(s not in message for s in rule.get("message_all", [])):
        return False
    if "message_any" in rule and not any(s in message for s in rule["message_any"]):
        return False
    if any(s in message for s in rule.get("message_none", [])):
        return False
    return True


def classify(name: str, message: str):
    """The first rule that explains a failure of test function `name`, or None."""
    for rule in RULES:
        if _match(rule, name, message):
            return rule
    return None
