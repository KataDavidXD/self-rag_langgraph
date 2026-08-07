from __future__ import annotations

import ast
import unittest
from pathlib import Path

OMINIRAG_ROOT = Path(__file__).resolve().parents[3]


def _active_files() -> list[Path]:
    longrag = OMINIRAG_ROOT / "longRAG_example" / "longrag_langgraph"
    selfrag = (
        OMINIRAG_ROOT
        / "self-rag_langgraph"
        / "self-rag-wtb"
        / "selfrag"
    )
    light_src = (
        OMINIRAG_ROOT
        / "A-Simplified-Core-Workflow-for-Enhancing-RAG"
        / "lightrag_core_simplified"
        / "src"
    )
    files = list(longrag.rglob("*.py"))
    files.extend(selfrag.rglob("*.py"))
    files.append(
        OMINIRAG_ROOT
        / "self-rag_langgraph"
        / "self-rag-wtb"
        / "wtb_integration.py"
    )
    files.extend(light_src.rglob("*.py"))
    return sorted(files)


class TestActiveRuntimeImports(unittest.TestCase):
    def test_active_child_runtime_never_imports_deleted_rag_contracts(self) -> None:
        offenders: list[str] = []
        for path in _active_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    if module == "rag_contracts" or module.startswith("rag_contracts."):
                        relative = path.relative_to(OMINIRAG_ROOT)
                        offenders.append(f"{relative}:{node.lineno} -> {module}")

        self.assertEqual(offenders, [], "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
