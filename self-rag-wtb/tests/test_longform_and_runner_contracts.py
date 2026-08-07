from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SELF_WTB_ROOT = Path(__file__).resolve().parents[1]
OMINIRAG_ROOT = Path(__file__).resolve().parents[3]
for path in (SELF_WTB_ROOT, OMINIRAG_ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


class _Config:
    mode = "always_retrieve"
    ndocs = 2
    max_new_tokens = 8
    threshold = 0.2
    beam_width = 2
    max_depth = 2
    w_rel = 1.0
    w_sup = 1.0
    w_use = 0.5
    use_seqscore = False


class TestLongformContract(unittest.TestCase):
    def test_historical_task_instructions_are_available_to_longform_prompt(self) -> None:
        constants = importlib.import_module("selfrag.constants")

        self.assertEqual(
            constants.TASK_INST["asqa"],
            "Answer the following question. The question may be ambiguous and "
            "have multiple correct answers, and in that case, you have to provide "
            "a long-form answer including all correct answers.",
        )
        self.assertIn("eli5", constants.TASK_INST)

        prompt_node = importlib.import_module(
            "selfrag.nodes.longform_prompt_node"
        ).build_longform_prompt_node()
        update = prompt_node({"question": "Why is the sky blue?", "task": "eli5"})

        self.assertIn(constants.TASK_INST["eli5"], update["prompt"])
        self.assertIn("Why is the sky blue?", update["prompt"])

    def test_longform_graph_builds_with_the_restored_original_contract(self) -> None:
        fake_vllm = types.ModuleType("vllm")

        class SamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_vllm.SamplingParams = SamplingParams
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            module = importlib.import_module("selfrag.graph_query_longform")
            graph = module.build_longform_query_graph(
                object(),
                {"[Retrieval]": 1, "[No Retrieval]": 2},
                {"[Relevant]": 3},
                {"[Fully supported]": 4},
                {"[Utility:5]": 5},
                _Config(),
            )

        self.assertEqual(
            set(graph.nodes),
            {
                "prepare_prompt",
                "retrieval_decision",
                "no_retrieval_generation",
                "init_beam",
                "beam_step",
                "assemble_output",
            },
        )

    def test_restored_longform_pipeline_runs_end_to_end(self) -> None:
        script = SELF_WTB_ROOT / "test_wtb_integration.py"
        probe = textwrap.dedent(
            f"""
            import importlib.util

            spec = importlib.util.spec_from_file_location("wtb_test_script", {str(script)!r})
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            raise SystemExit(module.main([module.test_longform_pipeline_e2e]))
            """
        )

        completed = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=SELF_WTB_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("longform pipeline e2e", completed.stdout)
        self.assertIn("1 passed, 0 failed", completed.stdout)


class TestWTBScriptExitContract(unittest.TestCase):
    def test_a_failed_test_makes_the_script_runner_exit_nonzero(self) -> None:
        script = SELF_WTB_ROOT / "test_wtb_integration.py"
        probe = textwrap.dedent(
            f"""
            import importlib.util

            spec = importlib.util.spec_from_file_location("wtb_test_script", {str(script)!r})
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            def intentional_failure():
                raise RuntimeError("intentional failure")

            raise SystemExit(module.main([intentional_failure]))
            """
        )

        completed = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=SELF_WTB_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
        self.assertIn("1 failed", completed.stdout)

    def test_an_all_green_test_list_returns_zero(self) -> None:
        script = SELF_WTB_ROOT / "test_wtb_integration.py"
        probe = textwrap.dedent(
            f"""
            import importlib.util

            spec = importlib.util.spec_from_file_location("wtb_test_script", {str(script)!r})
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            def passes():
                return None

            raise SystemExit(module.main([passes]))
            """
        )

        completed = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=SELF_WTB_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("1 passed, 0 failed", completed.stdout)


if __name__ == "__main__":
    unittest.main()
