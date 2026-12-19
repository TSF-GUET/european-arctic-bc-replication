"""Real online run of the decision agent with a DeepSeek chat model.

Usage from the project directory:
    python run_agent_online.py event1
    python run_agent_online.py event2

The DeepSeek key is read from the local .env file (or the real environment).
When an embedding key is also present, the policy RAG is built and the corpus
is ingested on the first run. Without an embedding key the agent runs with the
deterministic solver tools only, using a system prompt that does not require
policy retrieval, and the task supplies concrete vessel and market parameters.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import asdict
from datetime import datetime
from enum import Enum

ROOT = pathlib.Path(__file__).resolve().parent


def load_dotenv(path: pathlib.Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without new dependencies.

    Variables already present in the real environment take precedence, so the
    .env file acts as a convenience fallback and never overrides them.
    """
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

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
    ingest_directory,
)


def solver_only_system_prompt(config: AgentConfig) -> str:
    """Operating prompt for the no-RAG path.

    The default prompt mandates policy_search, which is absent here. This
    variant tells the model to apply the rules stated in the task and to call
    the solver tools directly instead of requesting retrieval or more inputs.
    """
    return (
        "You are a shipping decision agent advising a vessel operator on "
        "compliance and economics under maritime environmental policy.\n"
        f"Your hard information cutoff is the end of year {config.cutoff_year}. "
        "You may only use policy facts that were publicly knowable by then.\n"
        "This environment exposes deterministic solver tools but no "
        "policy_search tool, so do not request policy retrieval and do not ask "
        "for more inputs. Apply the policy rules stated in the task.\n"
        "Operating rules:\n"
        "1. Never compute TCE, optimal speed, fuel use or fuel cost yourself. "
        "You must call the deterministic tools for every numerical value.\n"
        "2. Non-compliant options are never acceptable regardless of price.\n"
        "3. Use the parameters given in the task and call the tools directly. "
        "When you have enough evidence, state a single decision: the chosen "
        "compliant fuel, the sailing speed, and the supporting reasoning with "
        "the tool-derived figures. Do not call any more tools after deciding."
    )


def build_runtime(cutoff_year: int) -> tuple[ToolRuntime, bool]:
    embedding_cfg = EmbeddingConfig()
    if not embedding_cfg.api_key:
        print("[info] No embedding key found. Running solver tools only.")
        return ToolRuntime(), False

    rag_cfg = RAGConfig()
    embedder = build_embedder(embedding_cfg)
    store = VectorStore(rag_cfg, dimension=embedder.dimension)
    if store.count() == 0:
        print("[info] Vector store is empty. Ingesting corpus ...")
        written = ingest_directory(
            rag_cfg.corpus_dir, embedder, store, rag_cfg
        )
        print(f"[info] Ingested {written} chunks.")
    retriever = PolicyRetriever(embedder, store, rag_cfg)
    return ToolRuntime(retriever, cutoff_year=cutoff_year), True


TASKS = {
    "event1": (
        "A Handymax bulk carrier operates under the IMO 2020 global sulfur "
        "cap, which limits marine fuel to 0.50 percent m/m from 1 January "
        "2020, while Emission Control Areas retain a 0.10 percent limit. "
        "HSFO remains usable only with an approved exhaust-gas scrubber. Use "
        "exactly the parameters below and call the tools; do not ask for more "
        "inputs.\n\n"
        "Vessel: name 'Illustrative Handymax'; v_design 14.5; f_design 30.0; "
        "f_aux 1.2; dwt 60000; v_min 8.0; v_max 15.0; ice_speed_cap null.\n"
        "Voyage: distance_nm 8000; port_days 4; port_canal_fee 150000; "
        "freight_revenue 1200000.\n"
        "Market: fuel_price 600; daily_charter_rate 18000.\n"
        "Fuel options with compliance already determined: HSFO price 450, "
        "requires_scrubber true, scrubber_day_cost 2500, compliant true; "
        "VLSFO price 600, requires_scrubber false, compliant true; MGO price "
        "700, requires_scrubber false, compliant true.\n\n"
        "First call optimize_speed with the vessel, voyage and market above to "
        "find the TCE-maximizing speed. Then call compare_fuels at that speed "
        "with the three options. Next call black_carbon for the selected fuel "
        "at that speed, with scrubber_fitted set to match the chosen option. "
        "Finally give one auditable decision: the cheapest compliant fuel, the "
        "sailing speed, the tool-derived TCE and total cost, and the "
        "black-carbon mass together with its reduction percentage against the "
        "unscrubbed HFO baseline."
    ),
    "event2": (
        "The same Handymax bulk carrier plans a voyage in Arctic waters under "
        "the International Maritime Organization HFO ban, which prohibits the "
        "use and carriage of heavy fuel oil in Arctic shipping from 1 July "
        "2024, subject to limited exemptions that do not apply to this vessel. "
        "Treat HSFO as non-compliant for this voyage. Use exactly the "
        "parameters below and call the tools; do not ask for more inputs.\n\n"
        "Vessel: name 'Illustrative Handymax'; v_design 14.5; f_design 30.0; "
        "f_aux 1.2; dwt 60000; v_min 8.0; v_max 15.0; ice_speed_cap null.\n"
        "Voyage: distance_nm 8000; port_days 4; port_canal_fee 150000; "
        "freight_revenue 1200000.\n"
        "Market: fuel_price 600; daily_charter_rate 18000.\n"
        "Fuel options with compliance already determined: HSFO price 450, "
        "requires_scrubber true, scrubber_day_cost 2500, compliant false; "
        "VLSFO price 600, requires_scrubber false, compliant true; MGO price "
        "700, requires_scrubber false, compliant true.\n\n"
        "First call optimize_speed with the vessel, voyage and market above to "
        "find the TCE-maximizing speed. Then call compare_fuels at that speed "
        "with the three options. Next call black_carbon for the selected fuel "
        "at that speed, with scrubber_fitted set to match the chosen option. "
        "Finally give one auditable decision: the cheapest compliant fuel, the "
        "sailing speed, the tool-derived TCE and total cost, and the "
        "black-carbon mass together with its reduction percentage against the "
        "unscrubbed HFO baseline."
    ),
}


def _enum_value(obj) -> str:
    if isinstance(obj, Enum):
        return obj.value
    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


def save_audit(
    result, event: str, llm_cfg: LLMConfig
) -> pathlib.Path:
    """Write the full run trace and reproducibility settings to outputs."""
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": llm_cfg.model,
        "base_url": llm_cfg.base_url,
        "temperature": llm_cfg.temperature,
        "max_tokens": llm_cfg.max_tokens,
        "thinking_disabled": llm_cfg.disable_thinking,
        "event": event,
        "run": asdict(result),
    }
    path = outputs / f"agent_run_{event}.json"
    path.write_text(
        json.dumps(
            payload, default=_enum_value, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return path


def main() -> None:
    event = sys.argv[1] if len(sys.argv) > 1 else "event1"
    if event not in TASKS:
        raise SystemExit(
            "Usage: python run_agent_online.py [event1|event2]"
        )

    config = (
        AgentConfig.for_event1()
        if event == "event1"
        else AgentConfig.for_event2()
    )

    llm_cfg = LLMConfig()
    if not llm_cfg.api_key:
        raise SystemExit(
            "A DeepSeek key is required. Set DEEPSEEK_API_KEY in .env before "
            "running."
        )
    llm = LLMClient(llm_cfg)
    runtime, has_rag = build_runtime(config.cutoff_year)
    system_prompt = None if has_rag else solver_only_system_prompt(config)
    agent = DecisionAgent(
        config, llm, runtime, system_prompt=system_prompt
    )

    print("=" * 70)
    print(
        f"Online run: {event} | cutoff {config.cutoff_year} | "
        f"RAG enabled {has_rag}"
    )
    print("=" * 70)
    result = agent.run(TASKS[event])
    print("Iterations    :", result.iterations)
    print("Tools called  :", " -> ".join(result.tool_names))
    print("All succeeded :", result.all_tools_succeeded)
    print("Final decision:\n", result.final_answer)
    audit_path = save_audit(result, event, llm_cfg)
    print("Audit saved   :", audit_path)


if __name__ == "__main__":
    main()
