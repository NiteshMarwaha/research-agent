"""
Per-tool call budgets — prevents a misbehaving or manipulated agent from hammering an external service.
"""

class ToolCallBudget:
    def __init__(self, limits: dict[str, int]):
        self.limits = dict(limits)
        self.counts: dict[str, int] = {name: 0 for name in limits}

    def consume(self, tool_name: str) -> None:
        if tool_name not in self.limits:
            # Unregistered tools have no budget enforced by this instance.
            return
        self.counts[tool_name] = self.counts.get(tool_name, 0) + 1
        if self.counts[tool_name] > self.limits[tool_name]:
            raise RuntimeError(f"Tool call budget exceeded for '{tool_name}': {self.counts[tool_name]}/{self.limits[tool_name]}")

    def remaining(self, tool_name: str) -> int:
        return self.limits.get(tool_name, 0) - self.counts.get(tool_name, 0)
    
    def reset(self) -> None:
        self.counts = {name: 0 for name in self.limits}