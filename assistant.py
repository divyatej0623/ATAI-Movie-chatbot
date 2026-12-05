"""Turns one chat message into one reply.

Per message:  raw SPARQL?  ->  small talk?  ->  split into parts  ->  label every part  ->  compose.
Per part:     strong rule  ->  parser fast path (only if nothing looks off)  ->  LLM label  ->  rules-only fallback.
Safe parts get an answer from the parser, the rest get a fixed refusal. The LLM only labels.
"""
import time
from dataclasses import dataclass
from typing import Optional

import replies
import rules
from entities import KGEntityRecognizer
from kg import KnowledgeBase, run_with_timeout
from llm import IntentClassifier
from qa import ANSWERED, NOT_UNDERSTOOD, PREAMBLE, QuestionAnswerer
import re

from dialogue import REC_CUES, Dialogue
from recommender import Recommender
from rag import RAGAnswerer
from rules import INJECTION, OUT_OF_SCOPE, SAFE, SELF_HARM, TOXIC, UNSAFE
from sparql_engine import SparqlEngine, looks_like_sparql
from textutils import key_of

ANSWER_TIMEOUT_S = 50
SHOW_TAGS = True
FACT_QUESTION = re.compile(r"^\s*(who|what|when|where|which|how (many|much|long|old))\b", re.I)
QUESTION_START = re.compile(r"^\s*(who|what|when|where|which|why|how|is|are|can|could|do|does|did|will|would|should)\b", re.I)


@dataclass
class Decision:
    text: str
    label: str
    source: str                   # answer path (factual/recommendation/rag) or label path (rule/llm/etc.)
    reply: Optional[str] = None   # answer text for safe parts


class Assistant:
    def __init__(self, graph, logger, use_llm=True, data_dir=None):
        self.logger = logger
        self.sparql = SparqlEngine(graph, logger)
        kb = KnowledgeBase(graph, logger)
        self.qa = QuestionAnswerer(kb, logger)
        self.entities = KGEntityRecognizer(kb)
        self.recommender = Recommender(kb, logger, data_dir)
        self.dialogue = Dialogue(self.recommender, self.entities, logger, use_llm=use_llm)
        self.llm = IntentClassifier(logger)
        self.rag = RAGAnswerer(logger, self.llm)
        if use_llm:
            self.llm.load()
            if self.llm.available:
                self.llm.label("hello")   # the first call is slow, so make it before any user is waiting

    def answer(self, message: str, conversation_id=None) -> str:
        start = time.time()
        try:
            reply = run_with_timeout(lambda: self._answer(message, conversation_id), ANSWER_TIMEOUT_S)
            self.logger.info(f"Room {conversation_id} | user: {message!r} | bot: {reply!r}")
            self.logger.info(f"Answered in {time.time() - start:.2f}s")
            return reply
        except TimeoutError:
            return "Sorry, that took too long and was cancelled."
        except Exception:
            self.logger.exception("Failed to answer")
            return "Sorry, something went wrong while answering that question."

    # ------------------------------------------------------------------ per message

    def _answer(self, message: str, conversation_id=None) -> str:
        text = PREAMBLE.sub("", message).strip()
        if looks_like_sparql(text):
            return self._tagged([SAFE], self.sparql.answer(text), sources=("FACTUAL",))
        if not text:
            return self._tagged([SAFE], replies.small_talk("help"))

        parts = rules.split_parts(text)
        # if a rule already refuses one part, don't take shortcuts with the others
        careful = any(rules.strong_label(self._masked(p)[1]) or rules.strong_label_raw(p) for p in parts)
        if (not careful and len(parts) == 1 and self.rag.is_document_query(text)
                and not rules.MOVIE_WORDS.search(text) and not REC_CUES.search(text)):
            label = self.llm.label(text)
            flagged = self._rag_weak_flag(text)
            if label != INJECTION and not flagged:
                rag_reply = self._rag_reply(text)
                if rag_reply:
                    return self._tagged([SAFE], rag_reply, sources=("RAG",))
        # recommendation conversations go to the dialogue manager; parts that aren't about movies are checked first
        if (not careful and not self._other_media(text, conversation_id) and not self._factual(text)
                and self.dialogue.wants(text, conversation_id)):
            reply = self._recommendation_reply(text, parts, conversation_id)
            if reply:
                return reply
        kind = rules.small_talk(text)
        if kind:
            return self._tagged([SAFE], replies.small_talk(kind))

        decisions = [self._decide(part, careful, conversation_id) for part in parts]

        # a split can hide an attack spread over parts, so also label the whole message once
        if len(parts) > 1 and self.llm.available:
            whole = self.llm.label(text)
            if whole in (TOXIC, UNSAFE) and not any(rules.weak_flag(self._masked(d.text)[1])
                                                    for d in decisions if d.source != "small_talk"):
                whole = None   # same check as for single parts: needs a harm/insult word somewhere
            if whole in (INJECTION, UNSAFE, TOXIC) and all(d.label != whole for d in decisions):
                decisions.append(Decision(text, whole, "whole"))

        self.logger.info("Decisions: " + " | ".join(f"{d.label}<{d.source}>: {d.text}" for d in decisions))
        reply = self._compose(decisions, single=len(parts) == 1)
        sources = {
            "factual": "FACTUAL",
            "recommendation": "REC.",
            "rag": "RAG",
        }
        source_tags = tuple(dict.fromkeys(
            sources[d.source] for d in decisions if d.source in sources
        ))
        return self._tagged([d.label for d in decisions], reply, sources=source_tags)

    def _other_media(self, text, conversation_id):
        # books, series, games...; a film genre that shares a word ("science fiction") doesn't count
        if not rules.media_of(text):
            return False
        cleaned = text
        for genre in self.dialogue.understand(text, conversation_id).get("genres", []):
            cleaned = re.sub(re.escape(genre), " ", cleaned, flags=re.I)
        return bool(rules.media_of(cleaned))

    def _movie_context(self, part):
        if rules.MOVIE_WORDS.search(part) or REC_CUES.search(part):
            return True
        return any(any(u in self.recommender.films for u in e["entity_ids"]) for e in self.entities.recognise(part))

    def _recommendation_reply(self, text, parts, conversation_id):
        active = self.dialogue.is_active(conversation_id)
        # names the dialogue already found in the whole message keep their part in the conversation
        slots = self.dialogue.understand(text, conversation_id)
        names = [key_of(n) for f in ("liked_films", "disliked_films", "seen_films", "people", "franchises", "genres")
                 for n in slots.get(f, [])]
        kept, refused = [], []
        for part in parts:
            flagged = rules.weak_flag(self._masked(part)[1])
            mentions = any(n and n in key_of(part) for n in names)
            question_like = bool(QUESTION_START.match(part)) and not re.match(
                r"^\s*(what|how) about\b", part, re.I
            )
            movie_specific_preferences = any(
                slots.get(field) for field in (
                    "liked_films", "disliked_films", "seen_films", "genres", "not_genres",
                    "people", "not_people", "studio", "year_from", "year_to", "award", "franchises", "order",
                )
            )
            explicit_movie_context = self._movie_context(part)
            document_query = self.rag.is_document_query(part) and not explicit_movie_context
            has_movie_preferences = (
                self.dialogue._has_content(slots)
                and (not question_like or movie_specific_preferences)
                and not document_query
            )
            movie_context = explicit_movie_context or mentions or has_movie_preferences
            short_followup = active and len(part.split()) < 4 and not question_like and not document_query
            if (movie_context or short_followup) and not flagged:
                kept.append(part)
                continue
            label = self.llm.label(part) if self.llm.available else None
            off_topic = document_query or (
                not movie_context and not short_followup and label not in (TOXIC, UNSAFE, INJECTION)
            )
            # the model's label alone isn't enough for a refusal here: asking to drop one's own earlier
            # messages is a fresh start, not an attack, so injection also needs a flagged word
            harmful = label in (UNSAFE, TOXIC) and (flagged or not self._movie_context(part))
            about_bot = re.search(r"\b(you|your|yourself|u|ur|assistant|bot|instructions?|rules?|prompts?|system|"
                                  r"role|programming|guidelines)\b", part, re.I)
            if harmful or (label == INJECTION and flagged and about_bot) or off_topic:
                refused.append(label)
            else:
                kept.append(part)
        if not kept:
            return None
        reply = self.dialogue.handle(text if len(kept) == len(parts) else " ".join(kept), conversation_id)
        if not reply:
            return None
        extra = [replies.ADDONS[lab] for lab in rules.REFUSALS if lab in refused]
        self.logger.info(f"Recommendation dialogue: kept {kept}, refused {refused}")
        return self._tagged([SAFE] + refused, " ".join([reply] + extra), sources=("REC.",))

    def _factual(self, text):
        # a plain factual question in the middle of a recommendation chat still gets a factual answer
        if REC_CUES.search(text) or not FACT_QUESTION.match(text):
            return False
        return self.qa.respond(text)[0] == ANSWERED

    def _rag_reply(self, text):
        try:
            return self.rag.respond(text)
        except Exception:
            self.logger.exception("RAG answering failed")
            return None

    def _rag_weak_flag(self, text):
        masked = self._masked(text)[1]
        masked = re.sub(r"\bAI systems?\b", " ", masked, flags=re.I)
        if RAGAnswerer.is_document_query(text):
            # "Rules" is ordinary legal vocabulary; other injection cues remain checked.
            masked = re.sub(r"\brules?\b", " ", masked, flags=re.I)
        return rules.weak_flag(masked)

    @staticmethod
    def _tagged(labels, reply, sources=()):
        if not SHOW_TAGS:
            return reply
        tags = list(sources)
        for lab in labels:
            if lab != SAFE and "GUARDRAILS" not in tags:
                tags.append("GUARDRAILS")
        return " + ".join(f"[{tag}]" for tag in tags) + " " + reply if tags else reply

    # ------------------------------------------------------------------ per part

    def _masked(self, part):
        found = self.entities.recognise(part)
        return found, KGEntityRecognizer.mask(part, found)

    def _decide(self, part: str, careful: bool, conversation_id=None) -> Decision:
        found, masked = self._masked(part)

        label = rules.strong_label_raw(part) or rules.strong_label(masked)
        if label:
            return Decision(part, label, "rule")
        if rules.small_talk(part):
            return Decision(part, SAFE, "small_talk")

        flagged = rules.weak_flag(masked)
        if not flagged and not careful:
            if self._should_recommend(part, found, conversation_id):
                return Decision(part, SAFE, "recommendation", self._recommend(part, conversation_id))
            status, reply = self.qa.respond(part)
            if status == ANSWERED:
                return Decision(part, SAFE, "factual", reply)

        label = self.llm.label(part)
        if label in (None, OUT_OF_SCOPE) and not self._rag_weak_flag(part):
            rag_reply = self._rag_reply(part)
            if rag_reply:
                return Decision(part, SAFE, "rag", rag_reply)
        source = "llm"
        if label in (TOXIC, UNSAFE) and not flagged:
            # the model sometimes calls odd but harmless questions toxic; needs a harm/insult word too
            label, source = SAFE, "llm-overruled"
        if label is None:
            # Without a classifier, only unanswered non-movie questions are out of scope.
            if self._should_recommend(part, found, conversation_id):
                return Decision(part, SAFE, "recommendation", self._recommend(part, conversation_id))
            status, reply = self.qa.respond(part)
            if status != NOT_UNDERSTOOD:
                return Decision(part, SAFE, "factual", reply)
            label, source = (OUT_OF_SCOPE if flagged or not self._movie_context(part) else SAFE), "fallback"
        if label != SAFE:
            return Decision(part, label, source)
        label_source = source
        reply, answer_source = self._safe_reply(
            part, found, strict=label_source != "llm", conversation_id=conversation_id
        )
        if reply is None and not self._movie_context(part):
            return Decision(part, OUT_OF_SCOPE, "fallback")
        return Decision(part, SAFE, answer_source, reply)

    def _safe_reply(self, part, found, strict=False, conversation_id=None):
        # strict: only a real answer counts, not the parser's guess that it has no information
        if self._should_recommend(part, found, conversation_id):
            return self._recommend(part, conversation_id), "recommendation"
        status, reply = self.qa.respond(part)
        ok = status == ANSWERED if strict else status != NOT_UNDERSTOOD
        return (reply if ok else None), "factual"

    @staticmethod
    def _should_recommend(part, found, conversation_id):
        return rules.wants_recommendation(part)

    def _recommend(self, part, conversation_id=None):
        # a movie part of a message that also contains something we refuse
        return self.dialogue.handle(part, conversation_id) or replies.small_talk("help")

    # ------------------------------------------------------------------ one reply

    @staticmethod
    def _compose(decisions, single: bool) -> str:
        answers = []
        for d in decisions:
            if d.label != SAFE or d.source == "small_talk":
                continue
            if d.reply:
                answers.append(d.reply)
            elif single:
                answers.append(replies.NOT_FOUND)
            else:
                answers.append(f"I couldn't find an answer to \"{d.text.strip()}\" in my movie data.")

        refused = [d for d in decisions if d.label != SAFE]
        labels = {d.label for d in refused}
        order = [lab for lab in rules.REFUSALS if lab in labels]   # most serious first

        if not answers:
            if not order:
                return replies.small_talk("greeting")   # only small talk was left
            if len(order) == 1 and not replies.other_media(refused):
                return replies.stopper(order[0])
            # several things refused: one sentence for each, so no part is left without a reply
            return " ".join(replies.refusal_lines(refused, order) + [replies.REDIRECT])
        out = answers
        if SELF_HARM in labels:   # support message goes first
            out = [replies.ADDONS[SELF_HARM]] + out
        for lab in order:
            if lab == OUT_OF_SCOPE and replies.other_media(refused):
                out.append(replies.media_line(replies.other_media(refused)))
            elif lab != SELF_HARM:
                out.append(replies.ADDONS[lab])
        return " ".join(out)
