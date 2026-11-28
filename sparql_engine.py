import re

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS


def clean_query(message: str) -> str:
    text = message.strip()
    keywords = r"\b(PREFIX|BASE|SELECT|ASK|CONSTRUCT|DESCRIBE)\b"
    match = re.search(keywords, text)
    if match:
        text = text[match.start():]
    else:
        text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#")).strip()
        match = re.search(keywords, text, flags=re.I)
        if match:
            text = text[match.start():]
    quotes = "`'\"‘’“”"
    text = re.sub(rf"^[{quotes}]+\s*(sparql\b)?\s*", "", text, flags=re.I)
    text = re.sub(rf"\s*[{quotes}]+$", "", text)
    return text.strip()


def looks_like_sparql(message: str) -> bool:
    return bool(re.search(r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", message)) and "{" in message


class SparqlEngine:
    # raw SPARQL from the chat (read-only: graph.query never runs updates)

    def __init__(self, graph: Graph, logger):
        self.graph = graph
        self.logger = logger

    def label_of(self, uri: URIRef) -> str:
        label = self.graph.value(uri, RDFS.label)
        return str(label) if label is not None else str(uri)

    def format_result(self, result) -> str:
        if result.type == "ASK":
            return "Yes" if result.askAnswer else "No"
        if result.type != "SELECT":
            return "Only SELECT and ASK queries are supported."
        answers = []
        for row in result:
            values = [v for v in row if isinstance(v, Literal)]
            if not values:
                values = [self.label_of(v) for v in row if isinstance(v, URIRef)]
            text = ", ".join(str(v) for v in values)
            if text and text not in answers:
                answers.append(text)
        if not answers:
            return "No results found."
        return answers[0] if len(answers) == 1 else "\n".join(answers)

    def answer(self, message: str) -> str:
        query = clean_query(message)
        try:
            return self.format_result(self.graph.query(query))
        except Exception as exc:  # bad sparql
            self.logger.info(f"Query failed: {exc}")
            return "Sorry, I could not execute that query. Please check that it is valid SPARQL."
