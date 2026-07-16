"""
Audit log — every tool call is appended to tool_audit.jsonl so any invocation can be reconstructed after the fact.
"""

import json
import time
from pathlib import Path

AUDIT_LOG_PATH = Path("tool_audit.jsonl")

def log_tool_call(tool: str, args: dict, agent_id: str, path: Path = AUDIT_LOG_PATH) -> None:
    entry = {"timestamp": time.time(), "tool": tool, "args": args, "agent_id": agent_id}
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")