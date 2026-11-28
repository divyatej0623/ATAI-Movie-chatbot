import re

from rapidfuzz import fuzz, process
from rdflib import Literal, URIRef
from rdflib.namespace import RDFS

from kg import DDIS_PLOT, DDIS_RATING, DDIS_TAG, RELEASE_DATE, WDT
from textutils import join_and, key_of, normalize, plural, strip_article

STOP = set("""
who whom whose what which when where why how is are was were be been am do does did has have had
having the a an of in on at to for by with from and or as that this these those it its their his
her him she he they them there than then i you me my please tell give name list show can could
would should will shall also any all some each both other not no yes into over under after before
during were tell
""".split())
GENERIC = set("""
movie movies film films picture pictures title year date number count
""".split())
SKIP = STOP | GENERIC

SORT_ASC = [("earliest",), ("oldest",), ("first", "released"), ("earliest", "released"), ("released", "first"),
            ("came", "out", "first"), ("first", "movie"), ("first", "film")]
SORT_DESC = [("latest",), ("newest",), ("most", "recent"), ("last", "released"), ("most", "recently"),
             ("released", "last"), ("last", "movie"), ("last", "film")]
COUNT_CUES = [("how", "many"), ("number", "of"), ("count", "of"), ("count",)]
# these words mean sorting by the graph's user rating
RATING_WORDS = {"rated", "rating", "ratings", "rate"}
RATING_SORT = {"highest": "highest", "best": "highest", "top": "highest", "lowest": "lowest", "worst": "lowest"}
MAX_LISTED = 10
# relations tried, in order, when a question says "by X" without naming one
BY_RELATIONS = ("director", "cast")
# "of"/"from" before a person means their films (directed or acted in), but only with a sort word;
# a year after them is a filter instead
OF_PERSON = re.compile(r"\b(of|from)\s+(?!(the\s+year\s+)?\d)", re.I)
MOVIE_WORD = re.compile(r"\b(movies?|films?)\b", re.I)
PLURAL = {"movies", "films", "works"}
SINGULAR = {"movie", "film", "work"}
TOP_N = 3   # a plural sort question lists this many
# "directed by X" next to a title only picks the film, it isn't the question
DIRECTED_BY = re.compile(r"\s*,?\s*(?:(?:which|that)\s+(?:was|is)\s+)?directed\s+by\s+(?P<who>.+?)\s*"
                         r"(?=,|\?|!|\.(?:\s|$)|$|\b(?:releas\w*|come out|came out)\b)", re.I)
BOOK_WORDS = re.compile(r"\b(novel|novels|book|books)\b")

# Filters over all films: date and rating comparisons, optionally negated
DATE_OPS = {"after": ">", "later than": ">", "since": ">=", "before": "<", "earlier than": "<", "prior to": "<",
            "until": "<=", "in": "=", "during": "=", "on": "=", "from": "="}
RATING_OPS = {"above": ">", "over": ">", "higher than": ">", "more than": ">", "greater than": ">",
              "at least": ">=", "below": "<", "under": "<", "less than": "<", "lower than": "<", "at most": "<="}
FLIP = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "=": "!=", "!=": "="}
DATE_RX = re.compile(r"\b(?P<op>" + "|".join(DATE_OPS) + r")\s+(?:the\s+year\s+)?(?P<val>\d{4}-\d{2}-\d{2}|\d{4})\b", re.I)
RATING_RX = re.compile(r"\b(?:rating|rated|score)\b[^.?!]{0,30}?\b(?P<op>" + "|".join(RATING_OPS) +
                       r")\s+(?P<val>\d+(?:\.\d+)?)", re.I)
RELEASE_CUE = re.compile(r"\b(released?|release date|came out|come out|premiered?|published|out)\b", re.I)
NEGATION = re.compile(r"\b(not|never|no)\b|n't\b", re.I)
DATE_DESC = {">": "released after", ">=": "released on or after", "<": "released before",
             "<=": "released on or before", "=": "released in", "!=": "not released in"}
RATING_DESC = {">": "with a user rating above", ">=": "with a user rating of at least", "<": "with a user rating below",
               "<=": "with a user rating of at most", "=": "with a user rating of", "!=": "without a user rating of"}


class Filter:
    def __init__(self, kind, op, value):
        self.kind, self.op, self.value = kind, op, value   # kind: "date" or "rating"

    @property
    def rel_key(self):
        return "release" if self.kind == "date" else "rating"

    def describe(self):
        desc = DATE_DESC if self.kind == "date" else RATING_DESC
        return f"{desc[self.op]} {self.value}"

    def match(self, v) -> bool:
        if v is None:
            return False
        if self.kind == "date":
            v, target = v[:len(self.value)], self.value   # a year compares years, a full date compares days
        else:
            target = float(self.value)
        return {">": v > target, ">=": v >= target, "<": v < target, "<=": v <= target,
                "=": v == target, "!=": v != target}[self.op]


def parse_filter(question: str):
    # a "not" shortly before the comparison flips it
    for rx, ops, kind in ((RATING_RX, RATING_OPS, "rating"), (DATE_RX, DATE_OPS, "date")):
        m = rx.search(question)
        if not m:
            continue
        op = ops[m.group("op").lower()]
        movie_from = m.group("op").lower() == "from" and MOVIE_WORD.search(question)   # "from" only counts as a date filter next to a movie word
        if kind == "date" and not (RELEASE_CUE.search(question) or op != "=" or movie_from):
            continue   # a bare year after "in" is not a release filter
        if NEGATION.search(question[max(0, m.start() - 40):m.start()]):
            op = FLIP[op]
        return Filter(kind, op, m.group("val"))
    return None


def finish(text: str) -> str:
    # avoid a doubled period at the end
    return re.sub(r"([.!?])\.$", r"\1", text)

# outcome of QuestionAnswerer.respond
ANSWERED = "answered"            # relation + entity found, reply has the answer
NO_DATA = "no_data"              # relation + entity found, but the graph has nothing for it
NOT_UNDERSTOOD = "not_understood"


def quoted_span(question: str):
    opening = re.search(r"(?:^|(?<=[\s(]))['\"‘“]", question)
    if not opening:
        return None
    closes = [m.start() for m in re.finditer(r"['\"’”](?=$|[\s?.,!;:)])", question)]
    closes = [c for c in closes if c > opening.end()]
    if not closes:
        return None
    span = question[opening.end():closes[-1]].strip()
    return span or None


def find_seq(tokens, seq):
    n = len(seq)
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n]) == seq:
            return i
    return -1


# Relation table: phrase -> predicate(s)

class Rel:
    def __init__(self, key, preds, phrases, noun, fwd=None, inv=None, symmetric=False, count_inv=None,
                 inv_words=(), skip_after=()):
        self.key = key
        self.pred_uris = [p if p.startswith("http") else WDT + p for p in preds]
        self.phrases = [tuple(normalize(p).split()) for p in phrases]
        self.noun = noun
        self.fwd = fwd or "The " + noun + " of {e}: {a}."
        self.inv = inv or "{e} is the " + noun + " of: {a}."
        self.symmetric = symmetric
        self.count_inv = count_inv
        self.inv_words = set(inv_words)   # words that mean the other direction
        self.skip_after = set(skip_after)  # ignore a phrase right after these words


RELATIONS = [
    Rel("director", ["P57"],
        ["directed by", "director", "directors", "directed", "direct", "directing"], "director",
        fwd="{e} was directed by {a}.", inv="{e} directed {a}.",
        count_inv="{e} directed {n} {movies}."),
    Rel("cast", ["P161"],
        ["cast", "cast members", "cast member", "actors", "actor", "actress", "actresses", "starring",
         "stars", "starred in", "star in", "played in", "appear in", "appeared in", "acted in",
         "act in", "plays in"], "cast member",
        fwd="The cast of {e} includes {a}.", inv="{e} appeared in {a}.",
        count_inv="{e} appeared in {n} {movies}."),
    Rel("screenwriter", ["P58", "P50"],
        ["screenplay", "screenwriter", "screenwriters", "wrote", "written by", "writer", "writers",
         "scriptwriter", "write", "screenplays", "author", "authors"], "writer",
        fwd="{e} was written by {a}.", inv="{e} wrote {a}.",
        count_inv="{e} wrote {n} {movies}."),
    Rel("composer", ["P86"],
        ["composer", "composers", "composed by", "composed", "music by", "music", "score"], "composer",
        fwd="The composer of {e} is {a}.", inv="{e} composed the music for {a}.",
        count_inv="{e} composed the music for {n} {movies}."),
    Rel("producer", ["P162"],
        ["producer", "producers", "produced by", "produced", "produce"], "producer",
        fwd="{e} was produced by {a}.", inv="{e} produced {a}.",
        count_inv="{e} produced {n} {movies}."),
    Rel("cinematographer", ["P344"],
        ["director of photography", "cinematographer", "cinematography", "photography"],
        "director of photography"),
    Rel("editor", ["P1040"],
        ["film editor", "editor", "edited by", "edited", "editors"], "film editor"),
    Rel("genre", ["P136"],
        ["genre", "genres", "kind of movie", "type of movie"], "genre",
        fwd="The genre of {e} is {a}.", inv="{e} is a genre of: {a}."),
    Rel("release", [RELEASE_DATE.replace(WDT, "")],
        ["release date", "released", "release", "come out", "came out", "comes out", "publication date",
         "published", "premiered", "premiere"], "release date",
        fwd="{e} was released on {a}.", inv="Released on {e}: {a}."),
    Rel("origin_country", ["P495"],
        ["country of origin", "countries of origin", "origin", "country", "countries", "made in"],
        "country of origin",
        fwd="The country of origin of {e} is {a}.", inv="{e} is the country of origin of: {a}."),
    Rel("award", ["P166"],
        ["awards", "award", "won", "win", "received", "receive", "prizes", "prize", "honors", "honours"],
        "award",
        fwd="{e} received the following awards: {a}.", inv="{e} was awarded to: {a}."),
    Rel("nominated", ["P1411"],
        ["nominated for", "nominations", "nomination", "nominated"], "nomination",
        fwd="{e} was nominated for: {a}.", inv="{e} nominated: {a}."),
    Rel("tag", [DDIS_TAG], ["user tags", "tags", "tag"], "user tag",
        fwd="The user tags of {e} are: {a}."),
    Rel("rating", [DDIS_RATING],
        ["user rating", "user ratings", "rating", "ratings", "rated", "imdb rating", "imdb score"], "user rating",
        fwd="{e} has a user rating of {a}."),
    Rel("imdb_id", ["P345"],
        ["imdb identifier", "imdb id", "imdb", "imdb code", "imdb number", "imdb link"], "IMDb identifier",
        fwd="The IMDb identifier of {e} is {a}.", inv="{e} is the IMDb identifier of {a}."),
    Rel("based_on", ["P144"],
        ["remakes", "remake", "remade", "based on", "adaptations", "adaptation", "adapted from"], "basis",
        fwd="{e} is based on {a}.", inv="{e} was the basis for {a}.",
        count_inv="{e} was the basis for {n} {movies}.",
        inv_words=("remakes", "remake", "remade", "adaptations", "adaptation")),
    Rel("language", ["P364", "P1412", "P407"],
        ["original language", "language", "languages", "spoken language", "languages spoken"],
        "language"),
    Rel("production_company", ["P272"],
        ["production company", "production companies", "studio", "studios"], "production company"),
    Rel("distributor", ["P750"],
        ["distributed by", "distributor", "distributors", "distribution company"], "distributor"),
    Rel("filming_location", ["P915"],
        ["filming location", "filming locations", "filmed", "shot"], "filming location"),
    Rel("narrative_location", ["P840"],
        ["narrative location", "set in", "takes place", "setting"], "narrative location"),
    Rel("characters", ["P674"], ["characters", "character"], "character"),
    Rel("voice_actor", ["P725"], ["voice actor", "voice actors", "voiced by", "voice"], "voice actor"),
    Rel("main_subject", ["P921"], ["main subject", "subject", "topic"], "main subject"),
    Rel("costume_designer", ["P2515"],
        ["costume designer", "costume designers", "costume design", "costumes", "costumed by", "costume"],
        "costume designer",
        fwd="The costume designer of {e} is {a}.", inv="{e} designed the costumes for {a}.",
        count_inv="{e} designed the costumes for {n} {movies}."),
    Rel("production_designer", ["P2554"],
        ["production designer", "production designers", "production design", "set designer"], "production designer",
        fwd="The production designer of {e} is {a}.", inv="{e} was the production designer of {a}."),
    Rel("executive_producer", ["P1431"],
        ["executive producer", "executive producers", "executive produced"], "executive producer",
        fwd="The executive producer of {e} is {a}.", inv="{e} was executive producer of {a}."),
    Rel("follows", ["P155"],
        ["prequel", "prequels", "follows", "preceded by", "comes before", "came before", "predecessor",
         "previous movie", "previous film"], "predecessor",
        fwd="{e} follows {a}.", inv="{e} is followed by {a}."),
    Rel("followed_by", ["P156"],
        ["sequel", "sequels", "followed by", "next movie", "next film", "successor", "comes after", "came after"],
        "sequel",
        fwd="{e} is followed by {a}.", inv="{e} follows {a}."),
    Rel("series", ["P179"], ["film series", "series", "part of the series", "part of a series"], "series",
        fwd="{e} is part of the series {a}.", inv="{e} includes {a}."),
    Rel("franchise", ["P8345"], ["media franchise", "franchise", "franchises"], "franchise",
        fwd="{e} belongs to the franchise {a}.", inv="The {e} franchise includes {a}."),
    Rel("box_office", ["P2142"],
        ["box office", "gross", "grossed", "grossing", "revenue", "earned", "earn", "earnings", "how much money"],
        "box office",
        fwd="The box office of {e} was {a}."),
    Rel("mpa_rating", ["P1657"],
        ["mpa rating", "mpaa rating", "mpa", "mpaa", "age rating", "parental rating", "film rating",
         "content rating", "certificate"], "MPA rating",
        fwd="{e} is rated {a} by the MPA."),
    Rel("performer", ["P175"], ["played by", "portrayed by", "portrayed", "played", "performer"], "performer",
        fwd="{e} was played by {a}.", inv="{e} played {a}."),
    Rel("color", ["P462"], ["black and white", "colour", "color", "in color"], "color",
        fwd="{e} is in {a}."),
    Rel("aspect_ratio", ["P2061"], ["aspect ratio"], "aspect ratio",
        fwd="The aspect ratio of {e} is {a}."),
    Rel("plot", [DDIS_PLOT],
        ["plot", "plots", "storyline", "story line", "synopsis", "summary", "summarize", "summarise",
         "what happens in", "about"], "plot",
        fwd="Here is the plot of {e}: {a}", skip_after=("movie", "movies", "film", "films", "something",
                                                        "anything", "one", "talk", "know", "are", "were")),
    Rel("father", ["P22"], ["father", "dad"], "father",
        fwd="The father of {e} is {a}.", inv="{e} is the father of {a}."),
    Rel("mother", ["P25"], ["mother", "mom", "mum"], "mother",
        fwd="The mother of {e} is {a}.", inv="{e} is the mother of {a}."),
    Rel("child", ["P40"], ["children", "child", "son", "sons", "daughter", "daughters", "kids"], "child",
        fwd="The children of {e} are {a}.", inv="{e} is a parent of {a}."),
    Rel("sibling", ["P3373"], ["sibling", "siblings", "brother", "brothers", "sister", "sisters"], "sibling",
        fwd="The siblings of {e} are {a}.", inv="{e} is a sibling of {a}.", symmetric=True),
    Rel("partner", ["P451"], ["partner", "partners", "boyfriend", "girlfriend", "dated"], "partner",
        fwd="The partners of {e} include {a}.", inv="{e} was a partner of {a}.", symmetric=True),
    Rel("occupation", ["P106"],
        ["occupation", "occupations", "profession", "professions", "job"], "occupation"),
    Rel("birth_place", ["P19"],
        ["place of birth", "birthplace", "born in", "born", "birth place"], "place of birth"),
    Rel("death_place", ["P20"],
        ["place of death", "death place", "died in", "died", "die"], "place of death"),
    Rel("birth_date", ["P569"],
        ["date of birth", "birth date", "birthday", "born on"], "date of birth",
        fwd="{e} was born on {a}."),
    Rel("death_date", ["P570"],
        ["date of death", "death date", "died on"], "date of death",
        fwd="{e} died on {a}."),
    Rel("citizenship", ["P27"],
        ["country of citizenship", "citizenship", "nationality", "citizen of"], "country of citizenship"),
    Rel("gender", ["P21"], ["gender", "sex"], "gender"),
    Rel("spouse", ["P26"],
        ["spouse", "married to", "wife", "husband", "married"], "spouse", symmetric=True),
    Rel("educated_at", ["P69"],
        ["educated at", "studied at", "alma mater", "university", "school"], "educational institution"),
    Rel("notable_work", ["P800"], ["notable work", "notable works", "famous for"], "notable work"),
]

# "when" + born/died means the date, not the place
WHEN_OVERRIDES = {"birth_place": "birth_date", "death_place": "death_date"}
REL_BY_KEY = {r.key: r for r in RELATIONS}
# not picked by a keyword: stands for anything the person directed or acted in
WORKS = Rel("works", ["P57", "P161"], [], "film")

PREAMBLE = re.compile(
    r"^\s*please answer this question(?:\s+with\s+an?\s+(?:factual|embedding)\s+approach)?\s*:?\s*",
    re.I)


def build_query(entity, pred: str, direction: str) -> str:
    pattern = f"<{entity}> <{pred}> ?answer" if direction == "fwd" else f"?answer <{pred}> <{entity}>"
    return (f"SELECT DISTINCT ?answer ?label WHERE {{ {pattern} . "
            f"OPTIONAL {{ ?answer <{RDFS.label}> ?label }} }}")


def show_literal(term, pred: str) -> str:
    text = str(term)
    if pred == DDIS_RATING:
        try:
            return f"{round(float(text), 2):g}"
        except ValueError:
            return text
    if pred.endswith("/P2142"):   # box office, no currency in the data
        try:
            return f"{float(text):,.0f}"
        except ValueError:
            return text
    if re.match(r"^\d{4}-\d{2}-\d{2}T00:00:00", text):   # some dates come with a time
        return text[:10]
    return text


class QuestionAnswerer:
    def __init__(self, kb, logger):
        self.kb = kb
        self.logger = logger
        # skip relations that have no triples in this graph
        self.relations = [r for r in RELATIONS if any(kb.has_pred(p) for p in r.pred_uris)]
        logger.info(f"Using {len(self.relations)} relations")
        self.single_word_phrases = {}
        for rel in self.relations:
            for ph in rel.phrases:
                if len(ph) == 1 and len(ph[0]) >= 5:
                    self.single_word_phrases.setdefault(ph[0], rel)

    # relation / modifier detection

    def detect(self, tokens):
        blocked = set()
        found = []
        for order, rel in enumerate(self.relations):
            for ph in rel.phrases:
                n = len(ph)
                for i in range(len(tokens) - n + 1):
                    if tuple(tokens[i:i + n]) == ph:
                        if i > 0 and tokens[i - 1] in rel.skip_after:
                            continue
                        found.append((n, -order, rel, i, i + n))

        sort = None   # (what to sort by, direction)
        if any(t in RATING_WORDS for t in tokens):
            for i, tok in enumerate(tokens):
                if tok in RATING_SORT:
                    sort = ("rating", RATING_SORT[tok])
                    blocked.add(i)
                    break
        for cues, mode in ((SORT_ASC, "earliest"), (SORT_DESC, "latest")):
            for cue in cues:
                i = find_seq(tokens, cue)
                if i >= 0 and sort is None:
                    sort = ("date", mode)
                    blocked.update(range(i, i + len(cue)))
        count_mode = False
        for cue in COUNT_CUES:
            i = find_seq(tokens, cue)
            if i >= 0:
                count_mode = True
                blocked.update(range(i, i + len(cue)))

        # with a sort word, "release date" / "rating" is the sort key, not what is being asked
        sort_rel = {"date": "release", "rating": "rating"}[sort[0]] if sort else None
        if sort_rel and any(f[2].key != sort_rel for f in found):
            for f in found:
                if f[2].key == sort_rel:
                    blocked.update(range(f[3], f[4]))
            found = [f for f in found if f[2].key != sort_rel]

        rel = None
        if found:
            best = max(found, key=lambda f: (f[0], f[1]))
            rel = best[2]
            for f in found:
                if f[2] is rel:
                    blocked.update(range(f[3], f[4]))
        else:
            # no phrase matched, try fuzzy on single words
            vocab = list(self.single_word_phrases)
            for i, tok in enumerate(tokens):
                if tok in SKIP or len(tok) < 5 or i in blocked:
                    continue
                hit = process.extractOne(tok, vocab, scorer=fuzz.ratio, score_cutoff=85)
                # an exact hit here means the phrase was skipped on purpose
                if hit and hit[0] != tok:
                    rel = self.single_word_phrases[hit[0]]
                    blocked.add(i)
                    break

        if rel and "when" in tokens and rel.key in WHEN_OVERRIDES:
            rel = REL_BY_KEY.get(WHEN_OVERRIDES[rel.key], rel)
        return rel, blocked, sort, count_mode

    # entity candidates

    def fuzzy_keys(self, k, out, quoted):
        # fuzzy lookup, adds the best label keys to out
        cutoff = 100 if len(k) < 5 else 84
        hits = [(ck, score) for ck, score, _ in process.extract(
            k, self.kb.keys, scorer=fuzz.ratio, limit=5, score_cutoff=cutoff)]
        compact = k.replace(" ", "")
        if len(compact) >= 5:
            for ck, score, _ in process.extract(
                    compact, self.kb.compact_keys, scorer=fuzz.ratio, limit=5, score_cutoff=88):
                hits += [(orig, score) for orig in self.kb.compact[ck]]
        for ck, score in hits:
            if ck not in out or score * len(k) > out[ck][0] * out[ck][2]:
                out[ck] = (score, quoted, len(k))

    def extract_entities(self, question, tokens, blocked):
        # normalize the question and match it against known labels, longest first,
        # fuzzy matching for typos.
        out = {}
        by_key = self.kb.by_key

        quoted = quoted_span(question)
        if quoted:
            k = key_of(quoted)
            if k in by_key:
                out[k] = (100, True, len(k))
            elif self.kb.title_keys(k):
                for fk in self.kb.title_keys(k):
                    out[fk] = (95, True, len(k))
            else:
                self.fuzzy_keys(k, out, True)

        # exact matches first, longest word sequences win
        used = set(blocked)
        for n in range(min(10, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                span = range(i, i + n)
                if any(j in used for j in span):
                    continue
                words = tokens[i:i + n]
                if all(w in SKIP for w in words) or (n == 1 and len(words[0]) < 3):
                    continue
                k = strip_article(" ".join(words))
                if k in by_key:
                    if k not in out:
                        out[k] = (100, False, len(k))
                    used.update(span)
                elif n >= 2 and words[0] not in SKIP and words[-1] not in SKIP and self.kb.title_keys(k):
                    # start of a longer title
                    for fk in self.kb.title_keys(k):
                        out.setdefault(fk, (95, False, len(k)))
                    used.update(span)

        # fuzzy matching (typos)
        run = []
        runs = []
        for i, tok in enumerate(tokens):
            if i in blocked:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append(tok)
        if run:
            runs.append(run)
        for words in runs:
            while words and words[0] in SKIP:
                words = words[1:]
            while words and words[-1] in SKIP:
                words = words[:-1]
            if not words:
                continue
            k = strip_article(" ".join(words))
            if k in by_key:
                out.setdefault(k, (100, False, len(k)))
                continue
            self.fuzzy_keys(k, out, False)
            # also try shorter pieces, one typo shouldn't ruin the whole span
            if len(words) <= 6:
                for i in range(len(words)):
                    for j in range(i + 1, len(words) + 1):
                        sub = words[i:j]
                        if (j - i == len(words) or sub[0] in SKIP or sub[-1] in SKIP
                                or (len(sub) == 1 and len(sub[0]) < 5)):
                            continue
                        sk = strip_article(" ".join(sub))
                        if sk not in by_key:
                            self.fuzzy_keys(sk, out, False)
        return out

    # answering

    def answer(self, question: str) -> str:
        return self.respond(question)[1]

    def respond(self, question: str):
        # returns (status, reply); status tells the guardrail if we understood the question
        status, reply = self._respond(question)
        return status, finish(reply)

    def key_value(self, term, kind):
        # release date (earliest one) or user rating of an entity, None if missing
        pred = URIRef(RELEASE_DATE if kind == "date" else DDIS_RATING)
        vals = [str(o) for o in self.kb.g.objects(term, pred)]
        if not vals:
            return None
        if kind == "date":
            return min(v[:10] for v in vals)
        try:
            return max(float(v) for v in vals)
        except ValueError:
            return None

    @staticmethod
    def show_key(value, kind):
        return value if kind == "date" else f"user rating {round(value, 2):g}"

    def pick(self, items, sort):
        # items: [(text, key value)]; the winners of a sort plus the winning value
        kind, mode = sort
        valued = [(t, v) for t, v in items if v is not None]
        if not valued:
            return [], None
        target = (min if mode in ("earliest", "lowest") else max)(v for _, v in valued)
        return sorted({t for t, v in valued if v == target}), target

    @staticmethod
    def wants_list(tokens):
        # a plural asks for a few, a singular for one
        return bool(PLURAL & set(tokens)) and not SINGULAR & set(tokens)

    def top(self, items, sort):
        # the best TOP_N by the sort key with their values; empty if fewer than two have values
        kind, mode = sort
        valued = sorted({(t, v) for t, v in items if v is not None}, key=lambda tv: tv[0])
        if len(valued) < 2:
            return ""
        valued.sort(key=lambda tv: tv[1], reverse=mode not in ("earliest", "lowest"))
        return join_and([f"{t} ({self.show_key(v, kind)})" for t, v in valued[:TOP_N]])

    def films_matching(self, flt, sort, count_mode, tokens=()):
        # questions about all films, without a movie or person: filters and global sorting
        films = [f for f in self.kb.films if f in self.kb.label]
        if flt:
            films = [f for f in films if flt.match(self.key_value(f, flt.kind))]
        desc = f" {flt.describe()}" if flt else ""
        if sort:
            kind, mode = sort
            items = [(self.kb.label[f], self.key_value(f, kind)) for f in films]
            word = "released" if kind == "date" else "rated"
            if self.wants_list(tokens):
                top = self.top(items, sort)
                if top:
                    return ANSWERED, f"The {mode} {word} movies{desc} are {top}."
            winners, target = self.pick(items, sort)
            if not winners:
                if films:   # the movies exist, the sort value doesn't
                    what = "release date" if kind == "date" else "user rating"
                    return NO_DATA, f"Sorry, none of the movies{desc} has a {what} in my data."
                return NO_DATA, f"Sorry, I found no movies{desc}."
            word = "released" if kind == "date" else "rated"
            return ANSWERED, (f"The {mode} {word} movie{desc} is {join_and(winners)} "
                              f"({self.show_key(target, kind)}).")
        n = len(films)
        if count_mode:
            return ANSWERED, f"I found {n} {'movie' if n == 1 else 'movies'} {flt.describe()}."
        if n == 0:
            return NO_DATA, f"Sorry, I found no movies {flt.describe()}."
        # show the best rated ones first when there are many
        films.sort(key=lambda f: (-(self.key_value(f, "rating") or 0), self.kb.label[f]))
        names = join_and(sorted(self.kb.label[f] for f in films[:MAX_LISTED]))
        if n <= MAX_LISTED:
            return ANSWERED, f"Movies {flt.describe()}: {names}."
        return ANSWERED, f"I found {n} movies {flt.describe()}. The {MAX_LISTED} best rated are: {names}."

    def collect(self, usable, inverse_only=False):
        # one query per (entity, predicate, direction)
        results = {}
        directions = set()
        for entity, combos in usable:
            if inverse_only and any(d == "inv" for _, d in combos):
                combos = [(p, d) for p, d in combos if d == "inv"]
            for pred, direction in combos:
                query = build_query(entity, pred, direction)
                self.logger.info(f"SPARQL: {query}")
                directions.add(direction)
                for row in self.kb.select(query):
                    term = row["answer"]
                    if isinstance(term, Literal):
                        text = show_literal(term, pred)
                    else:
                        # a few entities have no label, show the id then
                        text = str(row.get("label", "")) or str(term).rsplit("/", 1)[-1]
                    if text:
                        results[term] = text
        return results, directions

    def prefer_one_film(self, usable, question_norm):
        # several films share the title: keep the one whose full title was typed,
        # then the highest rated, then the most recent. Films also win over other things with that name
        # (novels, games). People sharing a name are still answered together.
        if len(usable) < 2:
            return usable
        if BOOK_WORDS.search(question_norm):   # asking about a novel or a book means the book, not the film
            books = [u for u in usable if u[0] not in self.kb.films]
            return books or usable
        films = [u for u in usable if u[0] in self.kb.films]
        if not films:
            return usable
        padded = f" {question_norm} "

        def typed(e):
            # length of the title if it was typed in full, so the longer title wins
            title = normalize(self.kb.label.get(e, ""))
            return len(title) if title and f" {title} " in padded else 0

        best = max(films, key=lambda u: (typed(u[0]), self.key_value(u[0], "rating") or -1.0,
                                         self.key_value(u[0], "date") or ""))
        return [best]

    def _respond(self, question: str):
        question = PREAMBLE.sub("", question).strip()
        tokens = normalize(question).split()
        flt = parse_filter(question)
        rel, blocked, sort, count_mode = self.detect(tokens)

        # no real relation asked, only a sort: the person is a director or an actor
        sort_rel = {"date": "release", "rating": "rating"}[sort[0]] if sort else None
        # sorting by one value while another one is asked for: also show the asked value
        also = rel.key if sort and rel and rel.key in ("release", "rating") and rel.key != sort_rel else None
        m = DIRECTED_BY.search(question)
        if m and not sort and not count_mode and not flt:
            # what is asked, without the "directed by X" part (else "directed" reads as the relation)
            asked = self.detect(normalize(question[:m.start()] + " " + question[m.end():]).split())[0]
            if asked is not None and asked.key != "director":
                answer = self.answer_with_director(question, m, asked)
                if answer:
                    return answer
        if rel is None or rel.key in ("release", "rating", sort_rel):
            if sort and OF_PERSON.search(question) and "by" not in tokens:
                # everything the person directed or acted in
                status, reply = self.answer_relation(WORKS, question, tokens, blocked, sort, flt, count_mode,
                                                     need_sort=True, works_of=True, also=also)
                if status == ANSWERED:
                    return status, reply
            if "by" in tokens:
                # what the person directed, else what they acted in
                for key in BY_RELATIONS:
                    by_rel = REL_BY_KEY[key]
                    if by_rel in self.relations:
                        status, reply = self.answer_relation(by_rel, question, tokens, blocked, sort, flt,
                                                             count_mode, need_sort=True, works_of=True, also=also)
                        if status == ANSWERED:
                            return status, reply

        if flt and (rel is None or rel.key == flt.rel_key):
            return self.films_matching(flt, sort, count_mode, tokens)
        if rel is None:
            return NOT_UNDERSTOOD, "Sorry, I could not work out what you want to know about."
        return self.answer_relation(rel, question, tokens, blocked, sort, flt, count_mode)

    def shown(self, entity, fallback=""):
        # the name to show, with the year when other things share the title
        label = self.kb.label.get(entity, fallback)
        if len(self.kb.by_key.get(key_of(label), ())) > 1:
            date = self.key_value(entity, "date")
            if date:
                return f"{label} ({date[:4]})"
        return label

    def answer_with_director(self, question, m, rel):
        # a title plus "directed by X": answer for the film with that title and director.
        # None if there is no title in the question, so the normal "by X" handling runs.
        who = m.group("who")
        rest = (question[:m.start()] + " " + question[m.end():]).strip()
        who_tokens = normalize(who).split()
        people = {e for k in self.extract_entities(who, who_tokens, set()) for e in self.kb.by_key[k]}
        tokens = normalize(rest).split()
        _, blocked, _, _ = self.detect(tokens)
        titles = {}   # film -> was it an exact title match
        for k, (score, _, _) in self.extract_entities(rest, tokens, blocked).items():
            for e in self.kb.by_key[k]:
                if e in self.kb.films:
                    titles[e] = titles.get(e, False) or score >= 95
        if not titles:
            return None
        if not people:   # director not recognised: answer the question without that part
            return self._respond(rest)
        director = URIRef(WDT + "P57")
        directors = {f: set(self.kb.g.objects(f, director)) for f in titles}
        matches = [f for f in titles if directors[f] & people]
        if matches:
            usable = [(f, self.kb.combos(f, rel)) for f in matches]
            usable = [u for u in usable if u[1]]
            if not usable:
                name = self.kb.label.get(matches[0], "that movie")
                return NO_DATA, f"Sorry, I have no information about the {rel.noun} of {name}."
            results, directions = self.collect(usable)
            if not results:
                return NO_DATA, f"Sorry, I found no {rel.noun} for {self.kb.label.get(matches[0], 'that movie')}."
            template = rel.fwd if directions == {"fwd"} else rel.inv if directions == {"inv"} else rel.fwd
            name = self.kb.label.get(matches[0], "") if rel.key == "release" else self.shown(matches[0])
            return ANSWERED, template.format(e=name, a=join_and(sorted(set(results.values()))))
        # the title exists, but not with that director: say who did direct it
        exact = [f for f, ok in titles.items() if ok and directors[f]]
        if not exact:
            return None
        person = self.kb.label.get(next(iter(people)), who)
        title = self.kb.label.get(exact[0], "")
        real = []
        for f in sorted(exact, key=lambda f: self.key_value(f, "date") or "")[:3]:
            year = (self.key_value(f, "date") or "")[:4]
            names = join_and(sorted(self.kb.label.get(d, str(d).rsplit("/", 1)[-1]) for d in directors[f]))
            real.append(f"{self.kb.label.get(f, '')}{f' ({year})' if year else ''} was directed by {names}")
        return ANSWERED, f"I couldn't find a movie called {title} directed by {person}. " + "; ".join(real) + "."

    def answer_relation(self, rel, question, tokens, blocked, sort, flt, count_mode, need_sort=False,
                        works_of=False, also=None):
        # need_sort: a sort was asked but none of the answers has the value -> NO_DATA, so the caller can
        # try another relation (the directed films may have no value while the acted-in ones do)
        # works_of: we want the films where the person is the director/cast, so only the inverse direction
        cands = self.extract_entities(question, tokens, blocked)
        ranked = []
        for k, (score, quoted, qlen) in cands.items():
            usable = []
            for e in self.kb.by_key[k]:
                combos = self.kb.combos(e, rel)
                if combos:
                    usable.append((e, combos))
            usable = self.prefer_one_film(usable, " ".join(tokens))
            ranked.append((bool(usable), quoted, qlen * score / 100, -len(k), k, usable))
        ranked.sort(key=lambda r: r[:4], reverse=True)   # ties: the shorter title wins
        if (not ranked or not ranked[0][0]) and sort and rel.key in ("release", "rating"):
            return self.films_matching(flt, sort, count_mode, tokens)
        if not ranked:
            return NOT_UNDERSTOOD, "Sorry, I could not find a movie or person from your question in the knowledge graph."
        if not ranked[0][0]:
            key = ranked[0][4]
            name = self.kb.label.get(self.kb.by_key[key][0], key)
            return NO_DATA, f"Sorry, I have no information about the {rel.noun} of {name}."

        inverse_only = works_of or bool(rel.inv_words & set(tokens))
        for has_data, _, _, _, key, usable in ranked[:3]:   # next candidate if the answers come out empty
            if not has_data:
                break
            results, directions = self.collect(usable, inverse_only)
            entity_label = (self.shown(usable[0][0], key) if len(usable) == 1 and rel.key != "release"
                            else self.kb.label.get(usable[0][0], key))
            if flt:
                results = {t: x for t, x in results.items() if flt.match(self.key_value(t, flt.kind))}
            if results:
                break
        if not results:
            return NO_DATA, f"Sorry, I found no {rel.noun} for {entity_label}" + (f" {flt.describe()}." if flt else ".")

        if sort:
            kind, mode = sort
            items = [(x, self.key_value(t, kind)) for t, x in results.items()]
            if self.wants_list(tokens):
                top = self.top(items, sort)
                if top:
                    word = "released" if kind == "date" else "rated"
                    return ANSWERED, f"The {mode} {word} works related to {entity_label} are {top}."
            winners, target = self.pick(items, sort)
            if winners:
                word = "released" if kind == "date" else "rated"
                reply = (f"The {mode} {word} work related to {entity_label} is "
                         f"{join_and(winners)} ({self.show_key(target, kind)}).")
                if also:   # the value that was actually asked for
                    k2 = "date" if also == "release" else "rating"
                    name = "release date" if k2 == "date" else "user rating"
                    vals = [self.key_value(t, k2) for t, x in results.items() if x in winners]
                    v = next((v for v in vals if v is not None), None)
                    reply += (f" Its {name} is {v if k2 == 'date' else f'{round(v, 2):g}'}." if v is not None
                              else f" I have no {name} for it.")
                return ANSWERED, reply
            if need_sort:
                return NO_DATA, f"Sorry, I found no {'release dates' if kind == 'date' else 'ratings'} for that."

        texts = sorted(set(results.values()))
        if count_mode:
            n = len(texts)
            if directions == {"inv"}:
                if rel.count_inv:
                    return ANSWERED, rel.count_inv.format(e=entity_label, n=n,
                                                          movies="movie" if n == 1 else "movies")
                return ANSWERED, f"{entity_label} is the {rel.noun} of {n} {'item' if n == 1 else 'items'}."
            return ANSWERED, f"{entity_label} has {n} {plural(rel.noun, n)}."
        template = rel.fwd if directions == {"fwd"} else rel.inv if directions == {"inv"} else rel.fwd
        return ANSWERED, template.format(e=entity_label, a=join_and(texts))
