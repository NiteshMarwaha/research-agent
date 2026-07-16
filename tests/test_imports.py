import importlib


def test_graph_module_imports_without_retry_signature_error():
    module = importlib.import_module("graph")
    assert hasattr(module, "build_graph")
