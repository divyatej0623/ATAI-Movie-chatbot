"""Answers questions on AI ethics and regulation from the provided documents.

Sources, in order: the EU AI Act (primary), the encyclical Magnifica Humanitas (fallback), the course script (extra
context). Per question: keyword search (BM25) + meaning search (embeddings), merged, then a cross-encoder reranks the
best pieces. The AI Act is used when its best piece is a good match, otherwise the encyclical. The slot LLM writes a
short answer from the top pieces only; the citation comes from the best piece, not from the model.
"""
import json
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "rag_data")
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

PRIMARY_OK = 1.0      # reranker score from which an AI Act piece counts as answering the question
FALLBACK_OK = 0.0     # same for the encyclical
SCRIPT_OK = 3.0       # the script is only added when it matches clearly
TOPIC_OK = -2.0       # below this nothing in the documents is about the question

TOPIC_RX = re.compile(
    r"\b(ai act|artificial intelligence act|regulation|regulat\w*|high[- ]risk|general[- ]purpose ai|gpai|"
    r"provider|deployer|conformity|notified bod\w*|annex|article \d+|recital|prohibited|biometric|"
    r"fundamental rights|transparency|systemic risk|penalt\w*|fines?|market surveillance|sandbox|"
    r"ethic\w*|encyclical|magnifica|humanitas|pope|leo xiv|church|catholic|human dignity|common good|"
    r"colonialism|algorithm\w*|machine learning|artificial intelligence|\bai\b|chatbot|deepfake|"
    r"data protection|privacy|surveillance|accountab\w*|bias|discriminat\w*|automation|robot\w*|"
    r"knowledge graph|embedding\w*|neural|transformer\w*|language model|llm)\b", re.I)

# naming one of the documents or its core terms is enough for a question to be about them
STRONG_TOPIC_RX = re.compile(
    r"\b(ai act|artificial intelligence act|eu regulation|the regulation|regulation \(eu\)|encyclical|magnifica|"
    r"humanitas|pope|leo xiv|annex [ivx]+|article \d+|recital \d*|high[- ]risk|general[- ]purpose ai|gpai|"
    r"prohibited (ai )?practices?|ai office|notified bod\w*|conformity assessment|systemic risk|ai literacy|"
    r"regulatory sandbox\w*|deep ?fakes?|biometric|social scoring|fundamental rights)\b", re.I)

REWRITE_SYSTEM = """Rewrite the user's follow-up as one complete, standalone question, using the previous question only
for context. The follow-up usually replaces part of the previous question: keep what it asks about and drop the
details it replaces. Reply with the question only.
Example: Previous question: What is the fine for using prohibited AI practices?
Follow-up: and for giving wrong information to authorities?
Question: What is the fine for giving wrong information to authorities?"""

ANSWER_SYSTEM = """You answer questions about AI ethics and AI regulation in a friendly chat.
Use only the numbered excerpts you are given. Rules:
- Answer in one or two short, natural sentences. Start with the answer itself; don't repeat the question.
- Keep exact numbers, amounts and wording from the excerpts (for example "10^25", "EUR 35 000 000", "7 %").
- Do not mention the excerpts, article numbers or paragraph numbers; the source is added for you.
- The answer is usually in excerpt [1], sometimes in other words than the question uses.
- If none of the excerpts answers the question, reply only: NOT_FOUND"""


def passage_text(chunk):
    return f"{chunk['title']}. {chunk['text']}" if chunk.get("title") else chunk["text"]


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:\^\d+)?", text.lower())


class RagAnswerer:
    def __init__(self, logger, writers=()):
        """writers: objects with complete(system, user, max_tokens) -> str, fastest first; the next one is
        only asked when the previous one finds nothing or gives a number that isn't in the excerpts."""
        self.logger = logger
        self.writers = [w for w in writers if w is not None and getattr(w, "model", None) is not None]
        self.ready = False
        self._memo = {}
        try:
            self._load()
            self.ready = True
        except Exception as exc:
            self.logger.warning(f"RAG not available: {exc}")

    def _load(self):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer
        start = time.time()
        with open(os.path.join(DATA, "chunks.json"), encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.vectors = np.load(os.path.join(DATA, "embeddings.npy")).astype("float32")
        self.by_source = {}
        for c in self.chunks:
            self.by_source.setdefault(c["source"], []).append(c["id"])
        self.bm25 = {s: BM25Okapi([tokens(passage_text(self.chunks[i])) for i in ids])
                     for s, ids in self.by_source.items()}
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)
        self.search("warm up", "ai_act")
        self.logger.info(f"RAG: {len(self.chunks)} pieces loaded in {time.time() - start:.1f}s")

    # ------------------------------------------------------------------ retrieval

    def search(self, question, source, k=5, pool=25):
        """Best pieces of one source as [(rerank score, chunk)], best first."""
        key = (question, source)
        if key not in self._memo:
            if len(self._memo) > 200:
                self._memo.clear()
            self._memo[key] = self._search(question, source, pool)
        return self._memo[key][:k]

    def _search(self, question, source, pool):
        ids = self.by_source.get(source, [])
        question = re.sub(r"\bdeep ?fakes?\b", "deep fake", question, flags=re.I)   # the Act's spelling
        if not ids:
            return []
        q = self.embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        dense = self.vectors[ids] @ q
        sparse = self.bm25[source].get_scores(tokens(question))
        # reciprocal rank fusion of the two rankings
        fused = {}
        for ranking in (np.argsort(-dense)[:pool], np.argsort(-sparse)[:pool]):
            for rank, j in enumerate(ranking):
                fused[ids[j]] = fused.get(ids[j], 0) + 1 / (60 + rank)
        candidates = sorted(fused, key=fused.get, reverse=True)[:pool]
        scores = self.reranker.predict([(question, passage_text(self.chunks[i])) for i in candidates])
        ranked = []
        for i, s in zip(candidates, scores):
            chunk = self.chunks[i]
            ranked.append((float(s) - (1.5 if chunk.get("recital") else 0), chunk))   # rules before explanations
        ranked.sort(key=lambda x: -x[0])
        return ranked

    def retrieve(self, question):
        """The pieces to answer from, following primary -> fallback, plus script context."""
        act = self.search(question, "ai_act")
        enc = self.search(question, "encyclical")
        script = self.search(question, "script", k=2)
        best = lambda hits: hits[0][0] if hits else -99
        top = max(best(act), best(enc), best(script))
        self.logger.info(f"RAG scores: act {best(act):.2f} ({act[0][1]['cite'] if act else '-'}), "
                         f"encyclical {best(enc):.2f} ({enc[0][1]['cite'] if enc else '-'}), script {best(script):.2f}")
        if best(act) >= PRIMARY_OK and best(act) >= best(enc) - 2:
            hits = act[:4]
        elif best(enc) >= FALLBACK_OK:
            hits = enc[:4]
        elif best(script) >= SCRIPT_OK and best(script) > max(best(act), best(enc)) + 3:
            hits, script = script, []        # only the course script is about it
        else:
            hits = sorted(act[:3] + enc[:3], key=lambda x: -x[0])[:4]
        hits = [h for h in hits[:2] if h[0] >= hits[0][0] - 4]      # only pieces close to the best one
        extra = [h for h in script if h[0] >= SCRIPT_OK]
        return hits, extra, top

    def topic_score(self, question):
        # how well the documents match: used by the router
        if not self.ready:
            return -99
        return max((h[0] for s in ("ai_act", "encyclical", "script") for h in self.search(question, s, k=1)),
                   default=-99)

    def rewrite(self, previous, follow_up):
        # "And what about SMEs?" -> a full question, so the search finds the right part
        if not self.writers:
            return f"{previous} {follow_up}"
        out = self.writers[0].complete(REWRITE_SYSTEM, f"Previous question: {previous}\nFollow-up: {follow_up}",
                                       max_tokens=60) or ""
        out = out.strip().strip('"').splitlines()[0] if out.strip() else ""
        self.logger.info(f"RAG follow-up rewritten: {out!r}")
        return out or f"{previous} {follow_up}"

    # ------------------------------------------------------------------ answering

    def answer(self, question):
        hits, extra, top = self.retrieve(question)
        if not hits or top < TOPIC_OK:
            return None
        pieces = [c for _, c in hits] + [c for _, c in extra]
        context = "\n\n".join(f"[{n + 1}] ({c['cite']}) {c['text']}" for n, c in enumerate(pieces))
        # the citation is the best piece found, so it always follows the primary -> fallback order
        text, used, not_found = None, pieces[0], False
        for writer in self.writers:
            start = time.time()
            raw = writer.complete(ANSWER_SYSTEM, f"Excerpts:\n{context}\n\nQuestion: {question}", max_tokens=110)
            self.logger.info(f"RAG answer ({time.time() - start:.2f}s): {raw!r}")
            text = re.sub(r"\s*SOURCE\b.*$", "", raw or "", flags=re.S).strip()
            not_found = "NOT_FOUND" in text
            if text and not not_found and self._numbers_grounded(text, pieces):
                break
            text = None
        if not_found and text is None and hits[0][0] < PRIMARY_OK:
            return ("I couldn't find that in the AI Act or in Magnifica Humanitas. Could you rephrase it, or "
                    "ask about another part of the documents?")
        if text is None:
            text = self._extract(question, used)
        return f"{text}\n({used['cite']})"

    @staticmethod
    def _numbers_grounded(text, pieces):
        # every number in the answer must appear in the excerpts
        context = " ".join(c["text"] for c in pieces).replace(" ", "")
        return all(n.replace(" ", "") in context for n in re.findall(r"\d[\d ,.]*\d|\d", text))

    def _extract(self, question, chunk):
        # no model or an ungrounded answer: the sentence of the best piece that matches the question best
        sentences = [s for s in re.split(r"(?<=[.;:])\s+", chunk["text"]) if len(s.split()) > 4] or [chunk["text"]]
        scores = self.reranker.predict([(question, s) for s in sentences])
        best = sentences[int(np.argmax(scores))]
        best = re.sub(r"^\(?[a-z0-9]{1,3}\)\s*|^\d+\.\s*", "", best).strip()
        return f"According to the document: {best[0].upper() + best[1:]}"
