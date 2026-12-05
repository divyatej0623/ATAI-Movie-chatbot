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
  and the local LLM labels unclear parts as `safe_in_scope`, `out_of_scope`, `toxic`, `unsafe` or
  `prompt_injection` when available. Without it, unanswered questions outside the movie and configured document
  sources are treated as out of scope. Retrieved-document answers use the local LLM when available, otherwise they return a concise source-grounded sentence.
- **Document Q&A (RAG):** questions classified as out of scope for movies are searched against the EU Artificial
  Intelligence Act and Pope Leo XIV's *Magnifica Humanitas*. Answers include a `[RAG]` tag and linked source
  citations. Documents are downloaded on first use and cached for 30 days under
  `~/.cache/atai-movie-chatbot/rag`; internet access is needed for the initial download.
- **Reply tags:** `[FACTUAL]` for graph answers, `[REC.]` for recommendations, `[GUARDRAILS]` for out-of-scope
  or refused requests, and `[RAG]` for document-based answers.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point: loads the graph and connects the agent to Speakeasy |
| `assistant.py` | Routes each message through the guardrails and composes the reply |
| `rules.py` | Splitting, small talk and rule-based labels |
| `llm.py` | Qwen2.5 classifier (labels from next-token scores) |
| `entities.py` | Finds and masks graph entities in a message |
| `qa.py` | Natural-language question parser and answers |
| `rag.py` | Retrieves and cites passages from the configured AI documents |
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
model, both fall back to rules. Category tags are enabled (`SHOW_TAGS` in `assistant.py`); RAG replies use `[RAG]`.
