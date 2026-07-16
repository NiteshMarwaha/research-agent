"""
ToolValidator — validates all tool arguments against a whitelist schema before any tool is allowed to execute. Never trust LLM-produced arguments blindly.
"""

from pydantic import BaseModel, field_validator

DANGEROUS_PATTERNS = ["DROP TABLE", "rm -rf", "DELETE FROM", "__import__", "os.system", "eval("]

class SearchInput(BaseModel):
    """
    Validated input for any search-style tool (web search, vector search).
    """
    query: str
    max_results: int = 5

    @field_validator("query")
    @classmethod
    def no_dangerous_patterns(cls, v: str) -> str:
        if len(v) > 500:
            raise ValueError("Query exceeds 500 chars")
        for pattern in DANGEROUS_PATTERNS:
            if pattern.lower() in v.lower():
                raise ValueError(f"Blocked pattern: {pattern}")
        return v.strip()

class ToolValidator:
    """
    Validates arguments for a named tool against its registered schema.
    """
    _SCHEMAS: dict[str, type[BaseModel]] = {"web_search": SearchInput, "vector_search": SearchInput}

    @classmethod
    def validate(cls, tool_name: str, **kwargs) -> BaseModel:
        schema = cls._SCHEMAS.get(tool_name)
        if schema is None:
            raise ValueError(f"No validation schema registered for tool: {tool_name}")
        return schema(**kwargs)