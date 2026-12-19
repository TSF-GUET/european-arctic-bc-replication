# POLAR — Replication and Validation Archive

This archive provides the code, prompts, policy corpus and derived analysis
outputs that support the manuscript *Gated Validation of an LLM-Assisted
Policy-Reading Layer for Black-Carbon Regulation in European Arctic Shipping*,
submitted to the *Journal of Marine Science and Engineering* (JMSE).

The study combines three components. First, a time-aware retrieval-augmented
LLM agent reads natural-language policy text and orchestrates tool calls.
Second, deterministic engineering and economic solvers compute speed, fuel
choice, total cost and emissions. Third, a dual-event quasi-experiment
estimates the observed response to the two regulations. The framework is a
gated validation framework rather than a free-form policy simulator, because
every policy decision must be grounded in a successful retrieval before a
solver runs.

## What is included

- `arctic_agent/` — the source package. It contains the deterministic solvers,
  the time-aware RAG stack, the dual-event difference-in-differences module,
  the tool-calling agent and every analysis routine used in the paper.
- `tests/` — standard-library `unittest` suites. No external test runner is
  required.
- `corpus/` — the policy documents used by the retrieval layer, stored as
  Markdown with explicit year metadata.
- `outputs/` — derived JSON and CSV results, the real analysis panel
  (`euarc_did_panel.parquet`) and the vector PDF figures. These are the
  processed outputs reported in the manuscript. The panel is built from public
  sources only and it contains no commercial data.
- `run_*.py` — one-command entry scripts. Each script runs one analysis block
  and writes its outputs into `outputs/`.
- `requirements.txt` and `.env.example` — dependencies and the list of
  environment variables.

## What is not included

- **Raw public data.** The large NetCDF and Parquet files are not deposited
  here. The download scripts in this archive retrieve them from their official
  providers, and the manuscript cites the original sources.
- **Restricted commercial data.** Long-history bunker and freight series sit
  behind a commercial licence, so they are not part of this public archive.
  The code that reads them is included, and a licensed local table can be
  supplied through the documented loader.
- **Secrets and local state.** The `.env` file, the virtual environment and
  the local vector store are excluded. No API key is stored in this archive.

## Repository layout

```
polar_replication_archive/
├── arctic_agent/            # source package
│   ├── solver.py            # deterministic speed, fuel and cost solvers
│   ├── emissions.py         # fuel and black-carbon emission accounting
│   ├── gate.py              # retrieval grounding gate
│   ├── leakage_audit.py     # parametric knowledge leakage audit
│   ├── rule_substitution.py # rule-versus-LLM substitution audit
│   ├── rag/                 # time-aware policy retrieval
│   ├── did/                 # dual-event difference-in-differences
│   ├── agent/               # bounded tool-calling agent
│   └── ...                  # analysis modules for each experiment
├── tests/                   # unittest suites
├── corpus/                  # policy documents with year metadata
├── outputs/                 # derived JSON, CSV and PDF figures
├── run_*.py                 # one-command replication scripts
├── requirements.txt
└── .env.example
```

## Installation

The archive targets Python 3.13. Create a virtual environment and install the
dependencies.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate      # macOS or Linux
pip install -r requirements.txt
```

The optional packages for reading NetCDF and Parquet files are listed as
comments in `requirements.txt`. They are needed only for the raw-data
download and alignment steps, and they are not needed for the test suite.

## Reproducing the results

Run the full test suite first. It covers the solvers, the RAG stack, the
causal estimators, the grounding gate and the two audits.

```bash
python -m unittest discover -s tests
```

Each analysis block is independent and writes to `outputs/`. The following
commands reproduce the main results. They run in the offline scripted mode and
need no API key.

```bash
python run_solver_scenarios.py   # deterministic engineering and economics
python run_event2_gate.py        # real grounding gate for the HFO ban
python run_gate_sensitivity.py   # gate threshold sensitivity
python run_rag_eval.py           # retrieval-augmented generation audit
python run_multiagent.py         # multi-agent decision stability
python run_ablation.py           # component ablations
python run_composition.py        # fuel and black-carbon composition
python run_robustness.py         # placebo and control specifications
python run_heterogeneity.py      # regional heterogeneity
python run_event_timing.py       # event-time and placebo timing
python run_matching.py           # port matching
python run_pandemic_did.py       # pandemic-period stratification
python run_region_inference.py   # few-cluster regional inference
python run_fwl_bootstrap.py      # Frisch-Waugh-Lovell bootstrap
python run_leakage_audit.py      # parametric knowledge leakage audit
python run_rule_substitution.py  # rule-versus-LLM substitution audit
```

The scripts that call a live chat model are named `*_online.py`. They require
API credentials through environment variables. Copy `.env.example` to `.env`
and fill in the values, or export the variables in your shell. The online
scripts are not needed to reproduce the offline results.

## Data sources

The public data are obtained from the following providers. Each source is
registered in `arctic_agent/data/sources.py`, and the download scripts encode
the retrieval steps.

- Norwegian Coastal Administration (Kystverket) historical AIS data.
- National Snow and Ice Data Center (NSIDC) sea-ice products.
- ARCO ERA5 reanalysis wind and wave fields.
- International Maritime Organization (IMO) policy documents.

Access to NSIDC and ERA5 requires a free Earthdata or Copernicus account. The
relevant variables are documented in `.env.example`.

## Licence

The code in this archive is released under the MIT License. The policy corpus
and the derived data outputs are licensed under the Creative Commons
Attribution 4.0 International License (CC BY 4.0). Third-party raw data remain
under the terms of their original providers.

## DOI and citation

The persistent DOI for this archive is **[ARCHIVE_DOI]**. The placeholder is
replaced with the identifier assigned by the repository after publication.
Please cite both the journal article and this archive when you reuse the code
or data.
