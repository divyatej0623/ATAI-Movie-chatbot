import csv
import os
import threading
import time
from collections import defaultdict

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

from textutils import key_of

WDT = "http://www.wikidata.org/prop/direct/"
DDIS_TAG = "http://ddis.ch/atai/tag"
DDIS_RATING = "http://ddis.ch/atai/rating"
DDIS_PLOT = "http://ddis.ch/atai/plot"   # our own predicate for the plots from plots.csv
RELEASE_DATE = WDT + "P577"
FILM = URIRef("http://www.wikidata.org/entity/Q11424")
MAX_PREFIX_KEYS = 8   # a title start shared by more labels than this is too generic to use


def run_with_timeout(fn, timeout: float):
    result = {}

    def target():
        try:
            result["value"] = fn()
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError("timed out")
    if "error" in result:
        raise result["error"]
    return result["value"]


def load_graph(path: str, logger) -> Graph:
    logger.info(f"Loading knowledge graph from {path} ...")
    start = time.time()
    graph = Graph()
    graph.parse(path, format="nt")
    logger.info(f"Loaded {len(graph)} triples in {time.time() - start:.1f}s")
    add_plots(graph, os.path.join(os.path.dirname(path), "plots.csv"), logger)
    return graph


def add_plots(graph: Graph, path: str, logger):
    # plots.csv holds one plot per film; they're added as triples so plot questions work like any other relation
    if not os.path.exists(path):
        logger.warning(f"No plots file at {path}, plot questions will not work")
        return
    pred = URIRef(DDIS_PLOT)
    n = 0
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            qid, plot = (row.get("qid") or "").strip(), (row.get("plot") or "").strip()
            if qid.startswith("http") and plot:
                plot = " ".join(plot.replace("<br />", " ").split())
                graph.add((URIRef(qid), pred, Literal(plot)))
                n += 1
    logger.info(f"Added {n} plots from {path}")


class KnowledgeBase:
    # the graph plus a label index, built once at startup

    def __init__(self, graph: Graph, logger):
        self.g = graph
        start = time.time()
        self.label = {}                      # entity -> label to show
        self.by_key = defaultdict(list)      # label key -> entities
        for s, o in graph.subject_objects(RDFS.label):
            if not isinstance(s, URIRef):
                continue
            text = str(o)
            self.label.setdefault(s, text)
            k = key_of(text)
            if k and s not in self.by_key[k]:
                self.by_key[k].append(s)
        self.keys = list(self.by_key)
        self.compact = defaultdict(list)
        for k in self.keys:
            self.compact[k.replace(" ", "")].append(k)
        self.compact_keys = list(self.compact)
        # starts of longer titles, at least two words
        self.prefix_keys = defaultdict(list)
        for k in self.keys:
            words = k.split()
            for n in range(2, len(words)):
                self.prefix_keys[" ".join(words[:n])].append(k)
        self.films = set(graph.subjects(URIRef(WDT + "P31"), FILM))
        logger.info(f"Indexed {len(self.keys)} label keys in {time.time() - start:.1f}s")

    def has_pred(self, uri: str) -> bool:
        return next(self.g.triples((None, URIRef(uri), None)), None) is not None

    def combos(self, entity, rel):
        # which (predicate, direction) pairs this entity actually has for the relation
        out = []
        for uri in rel.pred_uris:
            p = URIRef(uri)
            if (entity, p, None) in self.g:
                out.append((uri, "fwd"))
            if (None, p, entity) in self.g:
                out.append((uri, "inv"))
        return out

    def title_keys(self, prefix: str):
        keys = self.prefix_keys.get(prefix, [])
        return keys if len(keys) <= MAX_PREFIX_KEYS else []

    def select(self, query: str):
        return [row.asdict() for row in self.g.query(query)]

    def display(self, term):
        if isinstance(term, Literal):
            return str(term)
        return self.label.get(term)
