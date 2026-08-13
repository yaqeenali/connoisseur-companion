# Connoisseur Companion — Multimodal RAG & Agentic Recommendation System

> A restaurant and recipe recommendation engine built end to end: LLM-based data
> structuring, a multimodal (text + image) retrieval layer, a six-agent
> orchestration graph, and an MCP server/host that exposes the whole thing to a
> chat interface.

Capstone project for the **IBM RAG and Agentic AI Professional Certificate**.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-FF6F00)
![Chroma](https://img.shields.io/badge/Chroma-vector%20DB-4B32C3)
![MCP](https://img.shields.io/badge/MCP-FastMCP%203.1-000000)
![License](https://img.shields.io/badge/License-MIT-green)

---

## The problem

Traditional restaurant recommenders collapse a meal into a 1–5 star rating. That
throws away almost everything that determines whether someone will actually like
a place — the *vibe*, the plating, the regional cooking style, whether it fits a
dietary constraint.

This project keeps that signal. It ingests unstructured prose ("a moody,
candlelit room in Silver Lake serving lavender-rubbed chicken") and food
photography, turns both into retrievable structure, and reasons over them with a
team of specialized agents.

## Architecture

```
┌─ Module 1 ─ Data Foundation ───────────────────────────────────────┐
│  Raw culinary prose  ─┐                                            │
│                       ├─→ LLM extraction ─→ structured JSON        │
│  Food / visit images ─┘   (watsonx.ai)      + image captions       │
└────────────────────────────────┬───────────────────────────────────┘
                                 ▼
┌─ Module 2 ─ Multimodal Retrieval ──────────────────────────────────┐
│  text  → all-MiniLM embeddings ─→ Chroma "articles" index          │
│  image → CLIP embeddings       ─→ Chroma "images"   index          │
│                                                                    │
│  query → top-k from both → normalize → weighted fusion → ranked    │
│          (+ metadata filters: cuisine, price, rating)              │
└────────────────────────────────┬───────────────────────────────────┘
                                 ▼
┌─ Module 3 ─ Multi-Agent Orchestration (LangGraph) ─────────────────┐
│  Phase 1   User Profile Generator                                  │
│  Phase 2   RAG Retriever  ──(queries Module 2 indexes)             │
│  Phase 3   Food Trend Analyst  ┐                                   │
│            Food Style Expert   ├─ parallel (ThreadPoolExecutor)    │
│            Nutrition Expert    ┘                                   │
│  Phase 4   Recommendation Expert → final synthesis                 │
│                                                                    │
│  Shared AgentState threads through every node.                     │
└────────────────────────────────┬───────────────────────────────────┘
                                 ▼
┌─ Module 4 ─ MCP Integration ───────────────────────────────────────┐
│  Server  FastMCP  · 1 resource (culinary-map://california)         │
│                   · 3 tools (info / vibe search / review)          │
│  Client  stdio ClientSession + roots & sampling callbacks          │
│  Host    ReAct loop binding tools to an LLM, behind a Gradio UI    │
└────────────────────────────────────────────────────────────────────┘
```

---

## Module walkthrough

### Module 1 — Structuring generative input

Unstructured restaurant descriptions and user reviews are parsed by an LLM into
Pydantic-validated JSON. A multimodal model then captions recipe and visit
imagery so that visual content becomes searchable text.

**Output:** 210 structured restaurants, 109 captioned recipes, 10 augmented
reviews (`data/`).

| | |
|---|---|
| Batch structuring of raw text | ![](docs/screenshots/M1L1_structure_for_loop.png) |
| Multimodal recipe captioning | ![](docs/screenshots/M1L2_caption_all_recipes.png) |
| CLI data-management interface | ![](docs/screenshots/M1L3_new_data_entry_process.png) |

**Notebooks:** [`M1L1`](notebooks/M1L1_structure_text_data.ipynb) ·
[`M1L2`](notebooks/M1L2_process_multimodal_data.ipynb)

---

### Module 2 — Multimodal RAG

Two parallel Chroma indexes: restaurant articles embedded with a sentence
transformer, food images embedded with CLIP. Retrieval supports metadata
filtering (cuisine, price band, rating floor), and a fusion step normalizes
cosine scores across the two modalities so text and image evidence can be
compared on equal footing before final ranking.

| | |
|---|---|
| Vector index construction | ![](docs/screenshots/M2L1_multimodal_vector_index.png) |
| Filtered similarity retrieval | ![](docs/screenshots/M2L2_similarity_retrieval.png) |
| Cross-modal fusion + ranking | ![](docs/screenshots/M2L3_multimodal_fusion_results.png) |

**Notebooks:** [`M2L1`](notebooks/M2L1_multimodal_vector_index.ipynb) ·
[`M2L2`](notebooks/M2L2_similarity_retrieval_filtering.ipynb) ·
[`M2L3`](notebooks/M2L3_similarity_fusion_ranking.ipynb)

---

### Module 3 — Multi-agent system

Six agents, each with an explicit role, goal, and backstory, coordinated as a
staged graph over a shared `AgentState`:

| Agent | Responsibility |
|---|---|
| User Profile Generator | Turns visit history and social signals into a structured preference profile |
| RAG Retriever | Translates the profile into semantic queries against the Module 2 indexes |
| Food Trend Analyst | Scores candidates against current culinary movements |
| Food Style Expert | Matches cuisine type, regional variation, and flavor profile |
| Nutrition Expert | Screens for dietary restrictions, allergens, and nutritional balance |
| Recommendation Expert | Synthesizes all upstream signal into the final ranked answer |

The three analysis agents run concurrently, which is the main latency win in the
pipeline. A Gradio chatbot on top classifies intent and extracts preferences from
free-form input.

| | |
|---|---|
| Agent role definition | ![](docs/screenshots/M3L1_food_style_expert_goal.png) |
| Graph node implementation | ![](docs/screenshots/M3L2_node_analyze_styles.png) |
| Preference extraction | ![](docs/screenshots/M3L3_preference_extraction_test.png) |

**Notebooks:** [`M3L1`](notebooks/M3L1_design_specialized_agents.ipynb) ·
[`M3L2`](notebooks/M3L2_multi_agent_system.ipynb) ·
[`M3L3`](notebooks/M3L3_chatbot_interface.ipynb)

---

### Module 4 — Model Context Protocol

The data layer is repackaged as a **FastMCP server** exposing one resource and
three tools. A stdio client discovers and invokes them, implementing roots and
sampling callbacks so the server can delegate LLM completions back to the client
and never needs its own credentials. The host binds the discovered tool schemas
to a watsonx LLM in a ReAct loop behind a Gradio chat UI.

| Component | File | What it does |
|---|---|---|
| Server | [`server.py`](src/mcp_server/server.py) | `culinary-map://california` resource · `get_restaurant_info`, `recommend_by_vibe`, `get_review` |
| Client | [`client.py`](src/mcp_server/client.py) | stdio session, tool discovery, roots + sampling callbacks |
| Host | [`app.py`](src/mcp_server/app.py) | ReAct loop over discovered tools, Gradio chat UI |
| Test | [`test_server.py`](src/mcp_server/test_server.py) | End-to-end smoke test with assertions |

```bash
python src/mcp_server/test_server.py   # verify the server
python src/mcp_server/client.py        # tool discovery + sample calls
python src/mcp_server/app.py           # launch the chat UI
```

Tools are never hardcoded in the host — it reads schemas from the server at
runtime, so adding a tool to `server.py` surfaces it in the UI automatically.
The app runs without LLM credentials too, falling back to raw retrieval output
so the pipeline can be demonstrated offline.

| | |
|---|---|
| MCP server tool response | ![](docs/screenshots/M4L1_Configure_Tools_Data_MCP_Server.png) |
| Client tool discovery | ![](docs/screenshots/M4L2_Build_Test_MCP_Client.png) |
| Full MCP host application | ![](docs/screenshots/M4L3_Design_LLM_MCP_Host.png) |

> The original Module 4 lab ran in an ephemeral cloud environment and its
> sources weren't persisted. This implementation was rewritten against the
> actual corpus in `data/` — the lab's field names (`neighborhood`, `cuisine`,
> `vibes`, `review_text`) don't exist in these files, so the original code
> would not have run here.

**A note on the data.** Building this surfaced a quality issue in the Module 1
extraction: 210 records carry only 175 unique names. Some are genuinely
different venues sharing a name (*Velvet & Vine* in both Pasadena and Napa);
others are near-duplicate extractions of one venue (*The Copper Pot* at both
"Sacramento, Oak Park" and "Sacramento (Oak Park)"). Rather than silently
dedupe, the tools return `itemId` alongside every result, since it is the only
reliable identifier. Collapsing near-duplicates with fuzzy location matching is
the obvious next improvement.

---

## Tech stack

| Layer | Tools |
|---|---|
| LLMs | IBM watsonx.ai (Granite), OpenAI, Anthropic |
| Embeddings | `sentence-transformers` (MiniLM), CLIP |
| Vector store | Chroma |
| Orchestration | LangChain, LangGraph, ReAct |
| Protocol | Model Context Protocol (FastMCP) |
| Interface | Gradio |
| Validation | Pydantic |

---

## Running it

```bash
git clone https://github.com/<your-username>/connoisseur-companion.git
cd connoisseur-companion

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # then add your API keys
jupyter lab
```

Run the notebooks in module order — Module 2 depends on the JSON produced in
Module 1, and Module 3 queries the indexes built in Module 2.

Dependency sets diverge across modules (notably LangChain versions). If you hit
a resolver conflict, install per-module from the commented sections of
`requirements.txt` in separate environments.

---

## Repository layout

```
├── notebooks/          8 completed lab notebooks, M1L1 → M3L3
├── src/mcp_server/     MCP server, client, and Gradio host (Module 4)
├── data/               structured restaurant, review, and recipe JSON
├── docs/screenshots/   verified output for each lesson
├── requirements.txt
├── .env.example
├── NOTICE.md           attribution and licensing scope
└── LICENSE
```

---

## Attribution

Built on lab templates from the IBM Skills Network *RAG and Agentic AI*
Professional Certificate. Scaffolding code and narrative content in the notebooks
remain © IBM Corporation; my own contributions are MIT licensed. Original lab
instruction documents are not redistributed here. See [NOTICE.md](NOTICE.md).

Datasets are synthetic teaching data — the restaurants are fictional.

**Yaqeen Ali** · 2026
