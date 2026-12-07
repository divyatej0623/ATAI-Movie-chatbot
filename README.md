# ATAI Movie Chatbot

A conversational agent for the course *Advanced Topics in AI* (UZH, HS26), running on the Speakeasy platform.
It answers factual questions about movies from a Wikidata-based knowledge graph, recommends movies through a
multi-turn conversation, answers questions on AI ethics and regulation from the EU AI Act and the encyclical
*Magnifica Humanitas*, and uses guardrails to handle out-of-scope, toxic, unsafe and prompt-injection messages.
Every reply starts with its category: `[FACTUAL]`, `[REC.]`, `[RAG]` or `[GUARDRAILS]`.

## How it works

- **Routing:** clear harmful or injection messages are stopped by rules first. Then, in order: a question about
  AI ethics or regulation with nothing about movies goes to RAG; a recommendation conversation goes to the
  dialogue manager; otherwise the message is split into parts and each part is answered by the factual parser,
  by RAG, or labelled by the guardrail LLM. Mixed messages get one tag per part (`[FACTUAL] + [RAG]`).
- **Factual questions:** the graph is loaded with rdflib, entities are found through a label index with
  fuzzy matching (RapidFuzz), and a keyword table plus SPARQL templates answer the question.
- **Recommendations (multi-turn):** Qwen2.5-7B (4-bit, MLX) reads each message and returns its type and the
  preferences it sets; the code checks every name against the message and the graph and keeps one state per chat
  room. Liked movies get suggestions right away plus one question built from what they share; a broad wish gets
  popular picks plus a question about the period. Films are ranked by shared graph attributes and popularity.
- **RAG:** the documents are split into citable pieces (AI Act article paragraphs, annex points and recitals;
  numbered paragraphs of the encyclical; pages of the course script) and embedded once (`rag_build.py`). A question
  is searched with BM25 and bge-large embeddings, merged and reranked with a cross-encoder. The AI Act is used when
  it matches well, otherwise the encyclical, with the course script as extra context. Qwen2.5-7B writes a short
  answer from the best pieces only; the source, e.g. `(Regulation, Article 99(3))`, comes from the best piece.
  Follow-up questions are rewritten into full questions first.
- **Guardrails:** names from the graph are masked, rules catch clear cases, and Qwen2.5-3B labels unclear parts
  as `safe_in_scope`, `out_of_scope`, `toxic`, `unsafe` or `prompt_injection`; refusals come from fixed templates.

## Files

| File | Purpose |
|---|---|
| `main.py` | Entry point: loads the graph, connects to Speakeasy, one worker per chat room |
| `assistant.py` | Routing, guardrails and composing the reply with its category |
| `rag.py` | Retrieval (BM25 + embeddings + reranker), primary/fallback sources, grounded answers |
| `rag_build.py` | Builds `rag_data/` (document pieces and embeddings) once |
| `rag_data/` | The AI Act and encyclical (HTML), `chunks.json`, `embeddings.npy` |
| `dialogue.py` | Multi-turn recommendation chat: state per room, when to ask and when to recommend |
| `slots.py` | Qwen2.5-7B via MLX: message type and preferences, plus free text for RAG answers |
| `recommender.py` | Films from liked films or stated preferences, ranked and explained |
| `llm.py` | Qwen2.5-3B guardrail classifier (labels from next-token scores) |
| `rules.py` | Splitting, small talk and rule-based labels |
| `entities.py` | Finds and masks graph entities in a message |
| `qa.py` | Natural-language question parser and answers |
| `kg.py`, `textutils.py` | Graph loading, indexes, text helpers |
| `replies.py` | Reply templates |
| `sparql_engine.py` | Runs raw SPARQL queries |

## Running

Requires an Apple silicon Mac (MLX) and the packages in `requirements.txt`, plus the course's `speakeasypy`
client next to `main.py`. The movie dataset (`graph.nt` and the CSV files) is provided by the course and is not
included here. To rebuild the RAG index (needs the course script PDF): `python rag_build.py path/to/script.pdf`.

```bash
python main.py
```

Without MLX the recommendation dialogue falls back to a rule-based reader and RAG answers quote the best sentence
of the best piece.
