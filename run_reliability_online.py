"""Real online reliability study over repeated independent agent runs.

Each event is executed for ten independent runs at the fixed configuration
temperature. A fresh decision agent is created for every run, while the chat
client and the deterministic runtime are reused. The chat client is stateless,
so each run samples independently. The runs use the retrieval-augmented path,
and the policy search therefore grounds every decision.
"""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import run_agent_online as online  # noqa: E402
from arctic_agent.agent import (  # noqa: E402
    AgentConfig,
    DecisionAgent,
    LLMClient,
    LLMConfig,
    ToolRuntime,
)
from arctic_agent.rag import (  # noqa: E402
    EmbeddingConfig,
    PolicyRetriever,
    RAGConfig,
    VectorStore,
    build_embedder,
)
from arctic_agent.reliability import (  # noqa: E402
    EVENT_LABELS,
    outcome_from_result,
    run_reliability,
)

N_RUNS = 10


class OnlineAgentRunner:
    """Runner that executes one independent live agent run."""

    def __init__(self) -> None:
        llm_cfg = LLMConfig()
        if not llm_cfg.api_key:
            raise SystemExit(
                "A DeepSeek key is required. Set DEEPSEEK_API_KEY in .env."
            )
        self.temperature = llm_cfg.temperature
        self._llm = LLMClient(llm_cfg)

        # One shared local store and retriever. The events differ only in the
        # retrieval cutoff, and the local Qdrant client permits a single owner.
        embedding_cfg = EmbeddingConfig()
        if not embedding_cfg.api_key:
            raise SystemExit(
                "An embedding key is required for the grounded reliability runs."
            )
        rag_cfg = RAGConfig()
        embedder = build_embedder(embedding_cfg)
        store = VectorStore(rag_cfg, dimension=embedder.dimension)
        retriever = PolicyRetriever(embedder, store, rag_cfg)

        self._configs: dict[str, AgentConfig] = {}
        self._runtimes = {}
        for event in EVENT_LABELS:
            config = (
                AgentConfig.for_event1()
                if event == "event1"
                else AgentConfig.for_event2()
            )
            runtime = ToolRuntime(retriever, cutoff_year=config.cutoff_year)
            self._configs[event] = config
            self._runtimes[event] = runtime

    def run(self, event: str):
        agent = DecisionAgent(
            self._configs[event], self._llm, self._runtimes[event]
        )
        result = agent.run(online.TASKS[event])
        return outcome_from_result(result, 0, event)


def main() -> None:
    runner = OnlineAgentRunner()
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "deepseek-flash",
        "temperature": runner.temperature,
        "n_runs": N_RUNS,
        "events": {},
    }
    for event in EVENT_LABELS:
        print(f"Running {N_RUNS} independent online runs for {event} ...")
        report = run_reliability(
            runner, event, N_RUNS, runner.temperature
        )
        payload["events"][event] = json.loads(report.model_dump_json())

    out = ROOT / "outputs" / "reliability_online.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved:", out)
    for event in EVENT_LABELS:
        report = payload["events"][event]
        print(
            event,
            "agreement",
            round(report["agreement_rate"], 3),
            "wilson",
            [round(report["wilson_low"], 3), round(report["wilson_high"], 3)],
            "grounding",
            round(report["grounding_rate"], 3),
            "iterations",
            [report["iteration_min"], report["iteration_max"]],
            "modal",
            report["modal_fuel"],
        )


if __name__ == "__main__":
    main()
