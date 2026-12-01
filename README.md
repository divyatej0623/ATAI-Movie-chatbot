# ATAI Movie Chatbot

A movie chatbot for the course *Advanced Topics in AI* (UZH, HS26), running on the Speakeasy platform.
It answers factual questions about movies from a Wikidata-based knowledge graph and uses guardrails,
with help from an open-weight LLM (Qwen2.5), to handle out-of-scope, toxic, unsafe and prompt-injection
messages.

## How it works

- **Factual questions:** the graph is loaded with rdflib, entities are found through a label index with
  fuzzy matching (RapidFuzz), and a keyword table plus SPARQL templates answer the question.
- **Recommendations (multi-turn):** an open-weight LLM (Qwen2.5-7B, 4-bit, run with MLX) reads each message and
  returns its type (new request, refinement, answer, accepting a movie, more, why, ...) and the preferences it sets.
  The code checks every name against the message and the graph and keeps one state per chat room. Named movies lead
  to one clarifying question built from what they share in the graph; a broad wish leads to a question about the
  period. Recommendations come from shared graph attributes (director, writer, costume designer, cast, series,
  genre, country, decade, awards), ranked by popularity and rating from the ratings files, each with a short reason.
- **Guardrails:** each message is split into parts, names from the graph are masked, rules catch clear cases,
  and the LLM labels the unclear parts as `safe_in_scope`, `out_of_scope`, `toxic`, `unsafe` or
  `prompt_injection`. The LLM only classifies; replies come from fixed templates or the recommendation engine.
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
| `dialogue.py` | Multi-turn recommendation chat: state per room, when to ask and when to recommend |
| `slots.py` | LLM that reads the message type and preferences, plus checks on its output |
| `recommender.py` | Films from liked films or stated preferences, ranked and explained |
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

The recommendation dialogue uses Qwen2.5-7B-Instruct (4-bit) with MLX on Apple silicon (`pip install mlx-lm`);
the guardrails use Qwen2.5-3B-Instruct on a GPU (CUDA or Apple MPS) or a smaller model on the CPU. Without a
model, both fall back to rules. Category tags are switched off for this round (`SHOW_TAGS` in `assistant.py`).
