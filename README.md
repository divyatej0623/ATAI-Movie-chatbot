# ATAI Movie Chatbot

A movie chatbot for the course *Advanced Topics in AI* (UZH, HS26), running on the Speakeasy platform.
It answers factual questions about movies from a Wikidata-based knowledge graph and uses guardrails,
with help from an open-weight LLM (Qwen2.5), to handle out-of-scope, toxic, unsafe and prompt-injection
messages.

## How it works

- **Factual questions:** the graph is loaded with rdflib, entities are found through a label index with
  fuzzy matching (RapidFuzz), and a keyword table plus SPARQL templates answer the question.
- **Guardrails:** each message is split into parts, names from the graph are masked, rules catch clear cases,
  and the LLM labels the unclear parts as `safe_in_scope`, `out_of_scope`, `toxic`, `unsafe` or
  `prompt_injection`. The LLM only classifies; all replies come from fixed templates.
- **Replies** start with the labels, for example `[safe_in_scope] + [out_of_scope] ...`.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point: loads the graph and connects the agent to Speakeasy |
| `assistant.py` | Routes each message through the guardrails and composes the reply |
| `rules.py` | Splitting, small talk and rule-based labels |
| `llm.py` | Qwen2.5 classifier (labels from next-token scores) |
| `entities.py` | Finds and masks graph entities in a message |
| `qa.py` | Natural-language question parser and answers |
| `kg.py` | Graph loading and indexes |
| `replies.py` | All reply templates |
| `sparql_engine.py` | Runs raw SPARQL queries |
| `textutils.py` | Text normalisation helpers |

## Running

Requires Python 3 with `rdflib`, `rapidfuzz`, `torch`, `transformers` and the course's `speakeasypy` client
(placed next to `main.py`). The dataset (`graph.nt` and `plots.csv`) is provided by the course and is not
included here.

```bash
python main.py
```

The agent uses a GPU (CUDA or Apple MPS) when available, otherwise the CPU with a smaller model, and falls back
to rules only if no model can be loaded.
