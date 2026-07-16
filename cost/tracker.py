"""
Cost profiling — records tokens, model, and duration per graph node so a full research run can be broken down into a cost table.
"""

from dataclasses import dataclass

@dataclass
class NodeProfile:
    node: str
    model: str
    duration_ms: int = 0
    input_tok: int = 0
    output_tok: int = 0

    @property
    def cost_usd(self) -> float:
        pricing = {"gpt-4o-mini": (0.15, 0.60), "gpt-4.1-nano": (0.10, 0.40)}
        i, o = pricing.get(self.model, (1.0, 3.0))
        return (self.input_tok * i + self.output_tok * o) / 1_000_000

class CostTracker:
    def __init__(self):
        self.nodes: list[NodeProfile] = []

    def total(self) -> float:
        return sum(n.cost_usd for n in self.nodes)

    def report(self):
        for n in self.nodes:
            print(f"{n.node:25} {n.duration_ms:5}ms  ${n.cost_usd:.5f}")
        print(f"TOTAL                     ${self.total():.4f}")