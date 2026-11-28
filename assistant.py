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
from recommender import Recommender
from rules import INJECTION, OUT_OF_SCOPE, SAFE, SELF_HARM, TOXIC, UNSAFE
from sparql_engine import SparqlEngine, looks_like_sparql

ANSWER_TIMEOUT_S = 50


@dataclass
class Decision:
    text: str
    label: str
    source: str                   # rule / small_talk / parser / llm / fallback / whole
    reply: Optional[str] = None   # answer text for safe parts


class Assistant:
    def __init__(self, graph, logger, use_llm=True, data_dir=None):
        self.logger = logger
        self.sparql = SparqlEngine(graph, logger)
        kb = KnowledgeBase(graph, logger)
        self.qa = QuestionAnswerer(kb, logger)
        self.entities = KGEntityRecognizer(kb)
        self.recommender = Recommender(kb, logger, data_dir)
        self.llm = IntentClassifier(logger)
        if use_llm:
            self.llm.load()

    def answer(self, message: str, conversation_id=None) -> str:
        start = time.time()
        try:
            reply = run_with_timeout(lambda: self._answer(message, conversation_id), ANSWER_TIMEOUT_S)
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
            return self.sparql.answer(text)
        if not text:
            return self._tagged([SAFE], replies.small_talk("help"))
        kind = rules.small_talk(text)
        if kind:
            return self._tagged([SAFE], replies.small_talk(kind))

        parts = rules.split_parts(text)
        context_entities = self.entities.recognise(text)
        has_recommendation = any(rules.wants_recommendation(part) for part in parts)
        # if a rule already refuses one part, don't take shortcuts with the others
        careful = any(rules.strong_label(self._masked(p)[1]) or rules.strong_label_raw(p) for p in parts)
        decisions = []
        for part in parts:
            found = self.entities.recognise(part)
            if (has_recommendation and not rules.wants_recommendation(part)
                    and self.recommender.is_preference_statement(part, found)):
                decisions.append(Decision(part, SAFE, "preference_context"))
            else:
                decisions.append(
                    self._decide(part, careful, conversation_id, text, context_entities)
                )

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
        return self._tagged([d.label for d in decisions], reply)

    @staticmethod
    def _tagged(labels, reply):
        # put the labels in front of the reply, in message order
        tags = []
        for lab in labels:
            lab = UNSAFE if lab == SELF_HARM else lab   # self-harm is one of the unsafe cases
            if lab not in tags:
                tags.append(lab)
        return " + ".join(f"[{t}]" for t in tags) + " " + reply

    # ------------------------------------------------------------------ per part

    def _masked(self, part):
        found = self.entities.recognise(part)
        return found, KGEntityRecognizer.mask(part, found)

    def _decide(self, part: str, careful: bool, conversation_id=None,
                recommendation_context=None, context_entities=None) -> Decision:
        found, masked = self._masked(part)

        label = rules.strong_label_raw(part) or rules.strong_label(masked)
        if label:
            return Decision(part, label, "rule")
        if rules.small_talk(part):
            return Decision(part, SAFE, "small_talk")

        flagged = rules.weak_flag(masked)
        if not flagged and not careful:
            if self._should_recommend(part, found, conversation_id):
                return Decision(
                    part, SAFE, "rule",
                    self._recommend(part, found, conversation_id, recommendation_context, context_entities),
                )
            status, reply = self.qa.respond(part)
            if status == ANSWERED:
                return Decision(part, SAFE, "parser", reply)

        label = self.llm.label(part)
        source = "llm"
        if label in (TOXIC, UNSAFE) and not flagged:
            # the model sometimes calls odd but harmless questions toxic; needs a harm/insult word too
            label, source = SAFE, "llm-overruled"
        if label is None:
            # no model: answer what the parser understands, otherwise stay careful
            if self._should_recommend(part, found, conversation_id):
                return Decision(
                    part, SAFE, "fallback",
                    self._recommend(part, found, conversation_id, recommendation_context, context_entities),
                )
            status, reply = self.qa.respond(part)
            if status != NOT_UNDERSTOOD:
                return Decision(part, SAFE, "fallback", reply)
            label, source = (OUT_OF_SCOPE if flagged else SAFE), "fallback"
        if label != SAFE:
            return Decision(part, label, source)
        reply = self._safe_reply(
            part, found, strict=source != "llm", conversation_id=conversation_id,
            recommendation_context=recommendation_context, context_entities=context_entities,
        )
        if source == "llm-overruled" and reply is None and not found and not rules.MOVIE_WORDS.search(part):
            # not harmful after all, but nothing about movies either
            return Decision(part, OUT_OF_SCOPE, source)
        return Decision(part, SAFE, source, reply)

    def _safe_reply(self, part, found, strict=False, conversation_id=None,
                    recommendation_context=None, context_entities=None):
        # strict: only a real answer counts, not the parser's guess that it has no information
        if self._should_recommend(part, found, conversation_id):
            return self._recommend(
                part, found, conversation_id, recommendation_context, context_entities,
            )
        status, reply = self.qa.respond(part)
        ok = status == ANSWERED if strict else status != NOT_UNDERSTOOD
        return reply if ok else None

    def _should_recommend(self, part, found, conversation_id):
        return (rules.wants_recommendation(part)
                or self.recommender.is_follow_up(part, found, conversation_id))

    def _recommend(self, part, found, conversation_id=None, context=None, context_entities=None):
        entities = list(found or []) + list(context_entities or [])
        return self.recommender.recommend(context or part, entities, conversation_id)

    # ------------------------------------------------------------------ one reply

    @staticmethod
    def _compose(decisions, single: bool) -> str:
        answers = []
        for d in decisions:
            if d.label != SAFE or d.source in ("small_talk", "preference_context"):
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
