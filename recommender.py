"""Content-based movie recommendations over the knowledge graph.

Two ways in, one engine:
- liked films: find the attributes they share (rare ones count more) and look for other films with them;
- stated preferences: genres, people, country, period, studio, awards, used as filters.
Candidates are ranked by how well they match, then by popularity and rating from the ratings files.
"""
import csv
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process
from rdflib import URIRef
from rdflib.namespace import RDFS

from kg import DDIS_RATING, WDT
from textutils import join_and, key_of

ENTITY = "http://www.wikidata.org/entity/"
P31 = URIRef(WDT + "P31")
P179 = URIRef(WDT + "P179")
P577 = URIRef(WDT + "P577")

# feature -> (predicates, weight); the weight says how much a shared value tells about taste
FEATURES = {
    "director": (["P57"], 1.0),
    "writer": (["P58"], 0.8),
    "costume": (["P2515"], 0.9),
    "series": (["P179", "P8345"], 1.0),
    "composer": (["P86"], 0.5),
    "cast": (["P161"], 0.45),
    "photography": (["P344"], 0.4),
    "editor": (["P1040"], 0.3),
    "producer": (["P162"], 0.35),
    "studio": (["P272"], 0.4),
    "characters": (["P674"], 0.5),
    "genre": (["P136", "P31"], 0.7),
    "country": (["P495"], 0.45),
    "language": (["P364"], 0.25),
    "award": (["P166", "P1411"], 0.35),
    "decade": ([], 0.6),
}
PEOPLE = ("director", "writer", "cast", "composer", "costume", "photography", "editor", "producer")
ROLE_WORDS = {"director": "directed by", "writer": "written by", "cast": "starring", "composer": "music by",
              "costume": "costumes by", "photography": "shot by", "editor": "edited by",
              "producer": "produced by"}
FILM_TYPE = URIRef(ENTITY + "Q11424")
GENERIC_TYPES = {ENTITY + "Q11424"}   # "film" itself says nothing about taste

GENRE_ALIASES = {
    "cartoon": "animated", "cartoons": "animated", "animation": "animated", "animated movie": "animated",
    "sci fi": "science fiction", "scifi": "science fiction", "romcom": "romantic comedy",
    "rom com": "romantic comedy", "romantic": "romance", "scary": "horror", "funny": "comedy",
    "kids": "children s", "children": "children s", "family": "family", "documentaries": "documentary",
    "musicals": "musical", "superhero": "superhero", "war": "war", "biopic": "biographical",
    "detective": "detective", "noir": "film noir", "cowboy": "western",
}
DEMONYMS = {
    "american": "united states", "us": "united states", "usa": "united states", "america": "united states",
    "british": "united kingdom", "uk": "united kingdom", "english": "united kingdom", "england": "united kingdom",
    "french": "france", "german": "germany", "italian": "italy", "spanish": "spain", "japanese": "japan",
    "korean": "south korea", "korea": "south korea", "chinese": "people s republic of china",
    "china": "people s republic of china", "indian": "india", "swedish": "sweden", "danish": "denmark",
    "norwegian": "norway", "mexican": "mexico", "canadian": "canada", "australian": "australia",
    "russian": "russia", "soviet": "soviet union", "polish": "poland", "irish": "ireland", "swiss": "switzerland",
    "belgian": "belgium", "dutch": "netherlands", "brazilian": "brazil", "argentinian": "argentina",
    "austrian": "austria", "finnish": "finland", "greek": "greece", "turkish": "turkey", "iranian": "iran",
    "hong konger": "hong kong", "taiwanese": "taiwan", "thai": "thailand", "czech": "czech republic",
    "hungarian": "hungary", "portuguese": "portugal", "new zealander": "new zealand",
}


@dataclass
class Film:
    uri: str
    title: str
    year: int = None
    attrs: dict = field(default_factory=lambda: defaultdict(set))
    rating: float = None      # 0-5 from item_ratings.csv (or the users' mean)
    votes: int = 0            # how many users rated it


# award names that go with a job
ROLE_AWARD_WORDS = {"costume": r"costume", "composer": r"score|music", "photography": r"cinematography",
                    "editor": r"editing", "director": r"best director", "writer": r"screenplay|writing"}


@dataclass
class Prefs:
    liked: list = field(default_factory=list)       # film uris, in the order given
    disliked: set = field(default_factory=set)
    seen: set = field(default_factory=set)
    shown: set = field(default_factory=set)         # already recommended in this conversation
    genres: set = field(default_factory=set)        # genre keys (see Recommender.genre_values)
    not_genres: set = field(default_factory=set)
    people: set = field(default_factory=set)        # person uris, any role
    roles: dict = field(default_factory=dict)       # person uri -> the one role asked for ("cast" for "starring")
    not_people: set = field(default_factory=set)
    countries: set = field(default_factory=set)     # country uris
    studios: set = field(default_factory=set)       # studio uris
    franchises: set = field(default_factory=set)    # (feature, value): film series, franchises, characters
    year_from: int = None
    year_to: int = None
    award: bool = False
    awards: set = field(default_factory=set)        # specific award uris
    order: str = None                               # "oldest" / "newest" puts the matches in release order

    def empty(self):
        return not (self.liked or self.genres or self.people or self.countries or self.studios or self.franchises
                    or self.year_from or self.year_to or self.award or self.awards)


@dataclass
class Result:
    picks: list            # [(Film, reason)]
    shared: list           # [(feature, value, weight)] what the liked films have in common
    dropped: list          # preferences we had to leave out to find anything
    total: int             # how many films matched


class Recommender:
    def __init__(self, kb, logger, data_dir=None):
        self.kb = kb
        self.g = kb.g
        self.logger = logger
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "dataset")
        self.films = {}
        self.index = defaultdict(lambda: defaultdict(set))    # feature -> value -> film uris
        self._index_films()
        self._load_ratings()
        self._build_lexicons()
        self.idf = {f: {v: math.log(len(self.films) / len(us)) for v, us in vals.items()}
                    for f, vals in self.index.items()}
        logger.info(f"Recommender: {len(self.films)} films indexed")

    # ------------------------------------------------------------------ indexes

    def label(self, uri):
        return self.kb.label.get(URIRef(uri)) if not isinstance(uri, URIRef) else self.kb.label.get(uri)

    def _is_film(self, s):
        types = {str(t) for t in self.g.objects(s, P31)}
        if ENTITY + "Q11424" in types:
            return True
        # animated, short and documentary films are often typed only that way
        return any((self.kb.label.get(URIRef(t)) or "").endswith(" film") for t in types)

    def _index_films(self):
        candidates = set(self.kb.films)
        for t in {o for _, o in self.g.subject_objects(P31)}:
            if (self.kb.label.get(t) or "").endswith(" film"):
                candidates.update(self.g.subjects(P31, t))
        for s in candidates:
            uri = str(s)
            title = self.kb.label.get(s)
            # unlabelled films and the synthetic test entries (very long ids) can't be recommended sensibly
            if not title or len(uri.rsplit("Q", 1)[-1]) > 10:
                continue
            film = Film(uri, title)
            for date in self.g.objects(s, P577):
                m = re.match(r"(\d{4})", str(date))
                if m:
                    film.year = min(film.year or 9999, int(m.group(1)))
            self.films[uri] = film
        for feature, (pids, _) in FEATURES.items():
            for pid in pids:
                for s, o in self.g.subject_objects(URIRef(WDT + pid)):
                    film = self.films.get(str(s))
                    if film is None or str(o) in GENERIC_TYPES:
                        continue
                    film.attrs[feature].add(str(o))
                    self.index[feature][str(o)].add(film.uri)
        for film in self.films.values():
            if film.year:
                decade = f"{film.year // 10 * 10}s"
                film.attrs["decade"].add(decade)
                self.index["decade"][decade].add(film.uri)

    def _load_ratings(self):
        totals, counts = Counter(), Counter()
        path = os.path.join(self.data_dir, "user_ratings.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        totals[row["item_id"]] += float(row["rating"])
                        counts[row["item_id"]] += 1
                    except (KeyError, TypeError, ValueError):
                        continue
        items = {}
        path = os.path.join(self.data_dir, "item_ratings.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        items[row["item_id"]] = float(row["rating"])
                    except (KeyError, TypeError, ValueError):
                        continue
        for uri, film in self.films.items():
            film.votes = counts[uri]
            film.rating = items.get(uri, totals[uri] / counts[uri] if counts[uri] else None)

    def _build_lexicons(self):
        # genre words -> genre/type values, grouped so "western" covers "Western" and "Western film"
        self.genre_values = defaultdict(set)
        for value in self.index["genre"]:
            name = self.label(value)
            if not name:
                continue
            key = key_of(name)
            self.genre_values[key].add(value)
            if key.endswith(" film"):
                self.genre_values[key[:-5]].add(value)
        self.countries = defaultdict(set)
        for value in self.index["country"]:
            if self.label(value):
                self.countries[key_of(self.label(value))].add(value)
        self.studio_labels = {v: key_of(self.label(v)) for v in self.index["studio"] if self.label(v)}
        # people who worked on films, by name
        self.people = defaultdict(set)
        self.surnames = defaultdict(set)
        for feature in PEOPLE:
            for value in self.index[feature]:
                name = self.label(value)
                if name:
                    key = key_of(name)
                    self.people[key].add(value)
                    self.surnames[key.split()[-1]].add(value)
        self.people_keys = list(self.people)
        # film series, franchises and characters by their name without spaces ("spiderman", "jamesbond")
        self.franchise_names = defaultdict(set)
        for feature in ("series", "characters"):
            for value, films in self.index[feature].items():
                name = self.label(value)
                if not name or len(films) < 2:
                    continue
                key = re.sub(r"\b(in film|film series|films|film|trilogy|series|franchise|saga)\b", "", key_of(name))
                compact = re.sub(r"[^a-z0-9]", "", key)
                if len(compact) >= 4:
                    self.franchise_names[compact].add((feature, value))
        self.title_keys = defaultdict(list)
        for film in self.films.values():
            self.title_keys[key_of(film.title)].append(film.uri)
        self.title_list = list(self.title_keys)

    # ------------------------------------------------------------------ resolving names

    def credits(self, person):
        return sum(len(self.index[f].get(person, ())) for f in PEOPLE)

    def resolve_person(self, name):
        key = key_of(name)
        if not key:
            return None
        found = self.people.get(key) or (self.surnames.get(key) if " " not in key else None)
        if not found:
            hit = process.extractOne(key, self.people_keys, scorer=fuzz.ratio, score_cutoff=88)
            found = self.people.get(hit[0]) if hit else None
        return max(found, key=self.credits) if found else None

    def _person_candidates(self, name):
        key = key_of(name)
        if not key:
            return []
        found = self.people.get(key) or (self.surnames.get(key) if " " not in key else None)
        if not found:
            hit = process.extractOne(key, self.people_keys, scorer=fuzz.ratio, score_cutoff=88)
            found = self.people.get(hit[0]) if hit else None
        return list(found or [])

    def resolve_people(self, names, role=None):
        # people named together: among namesakes, prefer the ones who made films together, then the role asked
        options = [self._person_candidates(n) for n in names]
        films_of = {u: set().union(*(self.index[f].get(u, set()) for f in PEOPLE))
                    for cands in options for u in cands}
        out = []
        for i, cands in enumerate(options):
            if not cands:
                continue
            others = set().union(set(), *(films_of[u] for j, c in enumerate(options) if j != i for u in c))

            def score(u):
                together = len(films_of[u] & others)
                in_role = len(self.index[role].get(u, ())) if role else 0
                return (together, in_role, self.credits(u))
            out.append(max(cands, key=score))
        return out

    def is_person(self, name):
        key = key_of(name)
        return bool(self.people.get(key)) and not self.title_keys.get(key)

    def resolve_genre(self, word):
        key = re.sub(r"\s+(movies?|films?|ones?)$", "", key_of(word))
        key = GENRE_ALIASES.get(key, key)
        for k in (key, key + " film", re.sub(r"s$", "", key), GENRE_ALIASES.get(re.sub(r"s$", "", key), "")):
            if not k:
                continue
            if k in self.genre_values:
                return k if not k.endswith(" film") or k[:-5] not in self.genre_values else k[:-5]
        return None

    def resolve_country(self, word):
        key = key_of(word)
        key = DEMONYMS.get(key, key)
        return self.countries.get(key, set())

    def resolve_studio(self, word):
        key = key_of(word)
        if len(key) < 3:
            return set()
        return {v for v, lab in self.studio_labels.items() if re.search(rf"\b{re.escape(key)}\b", lab)}

    def resolve_franchise(self, words, partial=False):
        compact = re.sub(r"[^a-z0-9]", "", key_of(words))
        found = self.franchise_names.get(compact, set())
        if not found and partial and len(compact) >= 5:
            # "narnia" -> "The Chronicles of Narnia"; only when the word picks out very few franchises
            keys = [k for k in self.franchise_names if compact in k]
            if 0 < len(keys) <= 3:
                found = set().union(*(self.franchise_names[k] for k in keys))
        return found

    def resolve_title(self, title, context=()):
        """One film for a title. Several films share some titles; the one closest to the other liked films
        wins, then the most popular. A film series stands for its first film."""
        key = key_of(title)
        uris = list(self.title_keys.get(key, []))
        if not uris:
            for entity in self.kb.by_key.get(key, []):
                members = [str(s) for s in self.g.subjects(P179, entity) if str(s) in self.films]
                if members:
                    uris = [min(members, key=lambda u: self.films[u].year or 9999)]
                    break
        if not uris:
            starts = [u for k in self.kb.title_keys(key) for u in self.title_keys.get(k, [])]
            uris = starts
        if not uris:
            # a franchise name ("Narnia") stands for its first film
            members = {u for f, v in self.resolve_franchise(title, partial=True) for u in self.index[f].get(v, ())}
            uris = [min(members, key=lambda u: self.films[u].year or 9999)] if members else []
        if not uris:
            hit = process.extractOne(key, self.title_list, scorer=fuzz.ratio, score_cutoff=90)
            if not hit and len(key) >= 5:
                # short titles with a typo ("ghandi"): a bit looser, but same first letter and similar length
                hit = next((h for h in process.extract(key, self.title_list, scorer=fuzz.ratio, limit=5, score_cutoff=80)
                            if h[0][:1] == key[:1] and abs(len(h[0]) - len(key)) <= 2), None)
            uris = self.title_keys.get(hit[0], []) if hit else []
            if len(uris) > 1:
                uris = [max(uris, key=lambda u: self.films[u].votes)]
        if not uris:
            return None
        if len(uris) == 1:
            return uris[0]

        def closeness(uri):
            # weighted like the recommender itself: each kind of attribute once, with its best shared value
            others = [self.films[c] for c in context if c != uri and c in self.films]
            film = self.films[uri]
            shared = sum(max((FEATURES[f][1] * self.idf[f].get(v, 0) for v in film.attrs[f] & other.attrs[f]),
                             default=0)
                         for other in others for f in FEATURES)
            return shared, film.votes
        return max(uris, key=closeness)

    def resolve_titles(self, titles):
        # first the titles with one film, then the ambiguous ones, judged against the others
        first = {t: self.resolve_title(t) for t in titles}
        picked = [u for u in first.values() if u]
        out = []
        for t in titles:
            uri = self.resolve_title(t, context=picked)
            if uri and uri not in out:
                out.append(uri)
        return out

    # ------------------------------------------------------------------ what liked films share

    def shared_attributes(self, liked):
        films = [self.films[u] for u in liked if u in self.films]
        if not films:
            return []
        support = Counter((f, v) for film in films for f in FEATURES for v in film.attrs[f])
        need = 2 if len(films) > 1 else 1
        # with one liked film everything is "shared"; stick to what people usually mean by a similar movie
        single = ("director", "writer", "series", "cast", "genre", "composer", "country", "decade")
        scored = []
        for (f, v), n in support.items():
            if n < need or (len(films) == 1 and f not in single):
                continue
            idf = self.idf[f].get(v, 0)
            if idf < 0.5:        # shared by most films, says nothing
                continue
            # shared by all liked films counts clearly more than shared by some
            scored.append((f, v, FEATURES[f][1] * idf * (n / len(films)) ** 2))
        scored.sort(key=lambda x: -x[2])
        return scored[:8]

    # ------------------------------------------------------------------ recommending

    def _filters(self, p):
        # (name, test, order in which it is given up when nothing matches)
        out = []
        if p.genres:
            values = set().union(*(self.genre_values.get(g, set()) for g in p.genres))
            out.append(("genre", lambda f, vs=values: bool(f.attrs["genre"] & vs), 4))
        if p.people:
            for person in p.people:
                roles = [p.roles[person]] if person in p.roles else PEOPLE
                out.append((f"person:{person}",
                            lambda f, x=person, rs=roles: any(x in f.attrs[r] for r in rs), 9))
        if p.countries:
            out.append(("country", lambda f, vs=set(p.countries): bool(f.attrs["country"] & vs), 2))
        if p.studios:
            out.append(("studio", lambda f, vs=set(p.studios): bool(f.attrs["studio"] & vs), 1))
        if p.year_from or p.year_to:
            lo, hi = p.year_from or 0, p.year_to or 9999
            out.append(("period", lambda f: f.year is not None and lo <= f.year <= hi, 3))
        if p.awards:
            out.append(("award", lambda f, vs=set(p.awards): bool(f.attrs["award"] & vs), 5))
        elif p.award:
            out.append(("award", lambda f: bool(f.attrs["award"]), 0))
        if p.franchises:
            out.append(("franchise", lambda f, fr=set(p.franchises): any(v in f.attrs[k] for k, v in fr), 8))
        return out

    def _hard_excludes(self, p):
        bad_genres = set().union(*(self.genre_values.get(g, set()) for g in p.not_genres)) if p.not_genres else set()
        skip = set(p.liked) | p.disliked | p.seen | p.shown
        # other films with the same title as a liked one (remakes, older versions) aren't news either
        same_title = {key_of(self.films[u].title) for u in p.liked if u in self.films}

        def ok(film):
            if film.uri in skip or key_of(film.title) in same_title:
                return False
            if bad_genres and film.attrs["genre"] & bad_genres:
                return False
            if p.not_people and any(film.attrs[r] & p.not_people for r in PEOPLE):
                return False
            return True
        return ok

    def fits(self, uri, p):
        # does an already shown film still fit after the user narrowed things down?
        film = self.films[uri]
        q = Prefs(**{**p.__dict__, "shown": set()})
        return self._hard_excludes(q)(film) and all(test(film) for _, test, _ in self._filters(q))

    @staticmethod
    def popularity(film):
        rating = film.rating / 5 if film.rating is not None else 0.4
        return 0.55 * rating + 0.45 * min(math.log1p(film.votes) / math.log(101), 1)

    @staticmethod
    def match(film, shared):
        # each kind of attribute counts once, with its best value, so many small links can't outweigh a strong one
        best = {}
        for f, v, w in shared:
            if v in film.attrs[f]:
                # genres add up (horror + mystery is closer than horror alone); other kinds count once
                best[f] = best.get(f, 0) + w if f == "genre" else max(best.get(f, 0), w)
        return sum(best.values())

    def recommend(self, p: Prefs, n=3, keep=()) -> Result:
        # keep: preferences from the user's latest message, given up only when nothing else is left
        shared = self.shared_attributes(p.liked)
        tops = {}
        for f, _, w in shared:
            tops[f] = tops.get(f, 0) + w if f == "genre" else max(tops.get(f, 0), w)
        total_weight = sum(tops.values()) or 1
        ok = self._hard_excludes(p)
        filters = self._filters(p)
        dropped = []
        while True:
            pool = [f for f in self.films.values() if ok(f) and all(test(f) for _, test, _ in filters)]
            if shared:
                scored = []
                for film in pool:
                    match = self.match(film, shared) / total_weight
                    if match > 0:
                        scored.append((0.8 * match + 0.2 * self.popularity(film), film))
                if not scored and pool:
                    # what the user asked for has nothing in common with the liked films: the request wins
                    scored = [(self.popularity(film), film) for film in pool]
            else:
                scored = [(self.popularity(film), film) for film in pool]
            if scored or not filters:
                break
            if p.shown and not dropped:
                # better to show a movie again than to ignore what the user asked for
                p = Prefs(**{**p.__dict__, "shown": set()})
                ok = self._hard_excludes(p)
                dropped.append(None)
                continue
            # nothing fits everything: give up the least important preference and say so
            name, _, _ = min(filters, key=lambda x: (x[0] in keep, x[2]))
            dropped.append(name)
            filters = [x for x in filters if x[0] != name]
        scored.sort(key=lambda x: (-x[0], x[1].title))
        if p.order in ("oldest", "newest"):
            scored.sort(key=lambda x: (x[1].year or 9999) * (1 if p.order == "oldest" else -1))
        picks = [(film, self.reason(film, p, shared)) for _, film in scored[:n]]
        return Result(picks, shared, [d for d in dropped if d], len(scored))

    # ------------------------------------------------------------------ explaining

    def place(self, value):
        # "the United Kingdom", "Japan"
        name = self.label(value) or ""
        return "the " + name if re.match(r"(United|Republic|Netherlands|Philippines|Czech Republic|Soviet Union|"
                                         r"Democratic|People's|Kingdom|Federal)", name) else name

    def describe(self, feature, value, film=None):
        if feature == "decade":
            return f"from the {value}"
        name = self.label(value)
        if not name:
            return None
        if feature in ROLE_WORDS:
            return f"{ROLE_WORDS[feature]} {name}"
        if feature == "genre":
            art = "an" if name[:1].lower() in "aeiou" else "a"
            return f"{art} {name}" if "film" in name else f"{art} {name} film"
        if feature == "country":
            return f"from {self.place(value)}"
        if feature == "studio":
            return f"from {name}"
        if feature == "series":
            return f"part of {name}"
        if feature == "characters":
            return f"featuring {name}"
        if feature == "award":
            return f"won or was nominated for the {name}"
        if feature == "language":
            return f"in {name}"
        return None

    def reason(self, film, p, shared):
        parts, people_roles = [], defaultdict(list)
        quiet = ("studio", "editor", "producer", "language", "photography")
        links = [(f, v) for f, v, _ in shared if v in film.attrs[f] and f not in quiet]
        links += [(role, person) for person in p.people for role in ([p.roles[person]] if person in p.roles else PEOPLE)
                  if person in film.attrs[role]]
        links += [(k, v) for k, v in p.franchises if v in film.attrs[k]]
        for f, v in links:
            if f in ROLE_WORDS and self.label(v):
                if not people_roles[v]:
                    parts.append(("person", v))
                if f not in people_roles[v]:
                    people_roles[v].append(f)
            else:
                text = self.describe(f, v)
                if text and ("text", text) not in parts:
                    parts.append(("text", text))
        out = []
        for kind, value in parts[:1]:
            if kind == "text":
                out.append(value)
            else:
                # one person in several roles: "written and directed by X"
                verbs = [ROLE_WORDS[r].replace(" by", "") for r in people_roles[value][:2]]
                if verbs == ["starring"]:
                    # several actors the user asked for: name them together
                    stars = [v for k, v in parts if k == "person" and v in p.people
                             and people_roles[v] == ["cast"] and self.label(v)]
                    names = [self.label(v) for v in (stars if value in stars else [value])]
                    out.append(f"starring {join_and(names)}")
                else:
                    verbs = [v for v in verbs if v != "starring"] or ["starring"]
                    out.append(f"{' and '.join(verbs)} by {self.label(value)}" if verbs != ["starring"]
                               else f"starring {self.label(value)}")
        if not out and film.votes >= 60 and (film.rating or 0) >= 3.5:
            out.append("popular and highly rated")
        return join_and(out)

    def role_award(self, shared, feature):
        # an award the liked films share that belongs to this person's job (costumes -> costume design award)
        words = ROLE_AWARD_WORDS.get(feature)
        if not words:
            return None
        hits = [v for f, v, _ in shared if f == "award" and re.search(words, self.label(v) or "", re.I)]
        return min(hits, key=lambda v: (not (self.label(v) or "").startswith("Academy Award"), len(self.label(v))),
                   default=None)

    def shared_summary(self, shared):
        # a short sentence on what the liked films have in common, from labelled values only
        top = max((w for _, _, w in shared), default=0)
        crew = next(((f, v) for f, v, _ in shared if f in ROLE_AWARD_WORDS and f not in ("director", "writer")), None)
        if any(f in ("director", "writer", "series") for f, _, _ in shared):
            crew = None   # a shared director or series comes first
        award = self.role_award(shared, crew[0]) if crew else None
        if award:
            # the crew member and their award say more than the rest
            name = self.label(crew[1])
            job = {"costume": f"{name} designed the costumes", "composer": f"{name} wrote the music",
                   "photography": f"{name} was the cinematographer", "editor": f"{name} edited them"}[crew[0]]
            return f"{job}, and they won or were nominated for the {self.label(award)}"
        shared = [(f, v, w) for f, v, w in shared if f != "cast" or w >= top / 2]   # weak actor links are noise
        texts, roles, used = [], {}, set()
        genres = [re.sub(r" film$", "", self.label(v)) for f, v, _ in shared[:6] if f == "genre" and self.label(v)][:2]
        for f, v, _ in shared:
            if f in used and f not in ("director", "writer"):
                continue
            if f in ("cast", "editor", "producer", "photography", "studio", "language") and self.credits(v) < 15:
                continue   # little-known names don't explain much to the user
            used.add(f)
            if f == "genre" and len(genres) == 2:
                texts.append(f"they're {genres[0]} and {genres[1]} films")
                continue
            if f in ("director", "writer") and self.label(v):
                if v in roles:
                    roles[v].append(f)
                    continue
                roles[v] = [f]
                texts.append(("person", v))
            elif f == "decade":
                texts.append(f"they're from the {v}")
            elif self.label(v):
                name = self.label(v)
                texts.append({
                    "director": f"they were directed by {name}", "writer": f"they were written by {name}",
                    "costume": f"{name} designed the costumes", "composer": f"{name} wrote the music",
                    "cast": f"{name} is in them", "genre": f"they're {name}s" if "film" in name else f"they're {name} films",
                    "country": f"they come from {self.place(v)}", "series": f"they belong to {name}",
                    "award": f"they won or were nominated for the {name}",
                }.get(f, ""))
            texts = [t for t in texts if t]
            if len(texts) == 2:
                break
        out = []
        for t in texts:
            if isinstance(t, tuple):
                verbs = sorted(("directed" if r == "director" else "written") for r in roles[t[1]])
                out.append(f"they were {' and '.join(sorted(verbs, reverse=True))} by {self.label(t[1])}")
            else:
                out.append(t)
        return join_and(out)

    # ------------------------------------------------------------------ helping the dialogue

    def matching(self, p):
        # every film that fits the stated preferences, shown or seen ones included
        filters = self._filters(Prefs(**{**p.__dict__, "shown": set(), "seen": set()}))
        if not filters:
            return []
        return [f.uri for f in self.films.values() if all(test(f) for _, test, _ in filters)]

    def frequent_person(self, films, p, role="cast"):
        # the person who shows up most in these films, to suggest when the user has seen them all;
        # with a small set of matching films (one director's work) count over all of them
        pool = self.matching(p)
        if 3 <= len(pool) <= 60:
            films = pool
        counts = Counter(v for u in films if u in self.films for v in self.films[u].attrs[role])
        for person, n in sorted(counts.items(), key=lambda x: (-x[1], -self.credits(x[0]))):
            if n >= 2 and person not in p.people and person not in p.not_people and self.label(person):
                return person
        return None

    def ask_options(self, p, feature, k=3):
        # most common values among the current matches, to offer as examples in a question
        res = self.recommend(p, n=200)
        counts = Counter(v for film, _ in res.picks for v in film.attrs[feature] if feature == "decade" or self.label(v))
        return [v for v, _ in counts.most_common(k)]
