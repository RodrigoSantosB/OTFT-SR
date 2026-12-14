import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llmsr.rag import (
    CACHE_VERSION,
    ArxivLiteratureRAG,
    Paper,
    _exclude_paper,
    _search_arxiv,
    _reveals_oscillator1_equation,
)
from llmsr.config import Config
from llmsr.sampler import LocalLLM


class ArxivLiteratureRAGTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.tmp.name)
        self.papers = [
            Paper(
                paper_id="2301.00001",
                title="Nonlinear oscillator dynamics",
                abstract="A study of damping and restoring forces.",
                url="https://arxiv.org/abs/2301.00001",
                text=("Nonlinear oscillator dynamics describe restoring forces and damping. "
                      "This study analyzes trajectories, velocity, and acceleration. " * 15),
            ),
            Paper(
                paper_id="2301.00002",
                title="A less relevant paper",
                abstract="Other topic.",
                url="https://arxiv.org/abs/2301.00002",
                text=("A discussion of unrelated numerical methods and statistical tools. " * 15),
            ),
            Paper(
                paper_id="0907.5535",
                title="Dissipative dynamics of a qubit coupled to a nonlinear oscillator",
                abstract="A quantum two-level system coupled to an oscillator.",
                url="https://arxiv.org/abs/0907.5535",
                text=("A qubit is coupled to a nonlinear oscillator in a quantum device. " * 15),
            ),
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def _write_cache(self):
        cache_path = self.cache_dir / "oscillator1.json"
        cache_path.write_text(json.dumps({
            "cache_version": CACHE_VERSION,
            "problem_name": "oscillator1",
            "query": "nonlinear oscillator",
            "papers": [paper.__dict__ for paper in self.papers],
        }), encoding="utf-8")
        return cache_path

    def test_cache_is_used_without_online_search_and_context_has_citations(self):
        self._write_cache()
        rag = ArxivLiteratureRAG("oscillator1", cache_dir=self.cache_dir)
        with patch("llmsr.rag._search_arxiv", side_effect=AssertionError("unexpected network search")):
            passages = rag.retrieve("nonlinear oscillator damping")
        self.assertTrue(passages)
        self.assertEqual(passages[0].paper_id, "2301.00001")
        self.assertEqual(len({passage.paper_id for passage in passages}), len(passages))
        self.assertNotIn("0907.5535", {passage.paper_id for passage in passages})
        context = rag.format_context(passages)
        self.assertIn("arXiv:2301.00001", context)
        self.assertIn("Retrieved literature is scientific context", context)

    def test_cache_miss_and_arxiv_failure_raises_clear_error(self):
        rag = ArxivLiteratureRAG("oscillator1", cache_dir=self.cache_dir)
        with patch("llmsr.rag._search_arxiv", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "no literature cache exists"):
                rag.retrieve()

    def test_target_equation_is_filtered_but_general_literature_is_not(self):
        target = "a = F sin(omega*x) - alpha*v^3 - beta*x^3 - gamma*x*v - x*cos(x)"
        general = "Nonlinear damping and restoring forces shape oscillator trajectories."
        self.assertTrue(_reveals_oscillator1_equation(target))
        self.assertFalse(_reveals_oscillator1_equation(general))
        quantum = Paper("0907.5535", "Qubit and nonlinear oscillator", "quantum device", "", general)
        self.assertTrue(_exclude_paper("oscillator1", quantum))

    def test_benchmark_article_is_excluded_from_arxiv_results(self):
        atom = """<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry><id>https://arxiv.org/abs/2404.18400v3</id><title>Benchmark paper</title><summary>Oscillator benchmark.</summary></entry>
          <entry><id>https://arxiv.org/abs/2301.00001v1</id><title>Other oscillator paper</title><summary>Nonlinear damping.</summary></entry>
        </feed>""".encode()
        with patch("llmsr.rag._fetch_url", return_value=atom), patch(
            "llmsr.rag._extract_full_text", return_value="A technical discussion of oscillator dynamics. " * 12
        ):
            papers = _search_arxiv("oscillator1")
        self.assertEqual([paper.paper_id for paper in papers], ["2301.00001"])

    def test_manifest_records_retrieved_sources(self):
        rag = ArxivLiteratureRAG("oscillator1", cache_dir=self.cache_dir)
        self._write_cache()
        passages = rag.retrieve("oscillator dynamics")
        manifest = rag.write_run_manifest(self.cache_dir / "run", passages)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(payload["problem_name"], "oscillator1")
        self.assertEqual(payload["passages"][0]["paper_id"], passages[0].paper_id)

    def test_rag_disabled_preserves_baseline_prompt_without_network(self):
        llm = LocalLLM(samples_per_prompt=1)
        config = Config(use_rag=False)
        prompt = "task specification and function template"
        self.assertEqual(llm._compose_prompt(prompt, config), f"{llm._instruction_prompt}\n{prompt}")

    def test_rag_context_is_added_once_for_local_and_api_prompt_paths(self):
        llm = LocalLLM(samples_per_prompt=1)
        config = Config(use_rag=True, problem_name="oscillator1", rag_log_dir=self.cache_dir / "logs")
        passage = type("Retrieved", (), {
            "paper_id": "2301.00001", "title": "Oscillator study",
            "url": "https://arxiv.org/abs/2301.00001", "text": "Relevant passage", "score": 0.7,
        })()
        with patch("llmsr.rag.ArxivLiteratureRAG.retrieve", return_value=[passage]) as retrieve:
            with patch("llmsr.rag.ArxivLiteratureRAG.write_run_manifest") as manifest:
                local_prompt = llm._compose_prompt("template", config)
                api_prompt = llm._compose_prompt("template", config)
        self.assertIn("arXiv:2301.00001", local_prompt)
        self.assertEqual(local_prompt, api_prompt)
        retrieve.assert_called_once()
        manifest.assert_called_once()


if __name__ == "__main__":
    unittest.main()
