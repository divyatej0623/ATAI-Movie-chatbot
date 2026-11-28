"""Content-based movie recommendations over the Wikidata graph and ratings data."""
import csv
import math
import os
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from rdflib import URIRef

from kg import WDT
from textutils import key_of, normalize

FEATURES = {
    "genre": ("P136", 0.50),
    "director": ("P57", 0.20),
    "cast": ("P161", 0.18),
    "country": ("P495", 0.12),
}
YEAR_PREDICATE = URIRef(WDT + "P577")
YEAR_RX = re.compile(r"\b((?:18|19|20)\d{2})\b")
DECADE_RX = re.compile(r"\b(?:(?:in|from|during|before|after)\s+)?(?:the\s+)?((?:18|19|20)\d)0s\b", re.I)
YEAR_RANGE_RX = re.compile(r"\b(?:between|from)\s+((?:18|19|20)\d{2})\s+(?:and|to|through)\s+((?:18|19|20)\d{2})\b", re.I)
YEAR_BOUND_RX = re.compile(r"\b(before|earlier than|after|later than|since|from|in|during|released in)\s+(?:the\s+year\s+)?((?:18|19|20)\d{2})\b", re.I)
NEGATIVE_RX = re.compile(
    r"\b(?:not|no|without|avoid|avoiding|exclude|excluding|except|dislike|hate|"
    r"don t want|do not want|don t like|do not like|never)\b",
    re.I,
)
LIKED_FILM_RX = re.compile(r"\b(like|liked|love|loved|enjoy|enjoyed|favorite|favourite|similar to)\b", re.I)
SEEN_FILM_RX = re.compile(r"\b(watched|seen|saw|already watched|already seen|have seen)\b", re.I)

FEATURE_NAMES = {
    "genre": "genre",
    "director": "director",
    "cast": "actor",
    "country": "country of origin",
}
RELAX_PRIORITY = {"country": 1, "cast": 2, "director": 3, "genre": 5}


@dataclass
class Film:
    qid: str
    title: str
    attrs: dict = field(default_factory=dict)
    year: int = None
    rating: float = None
    popularity: int = 0


@dataclass
class Profile:
    preferences: dict = field(default_factory=lambda: defaultdict(set))
    avoided: dict = field(default_factory=lambda: defaultdict(set))
    required: dict = field(default_factory=lambda: defaultdict(set))
    excluded: set = field(default_factory=set)
    year_min: int = None
    year_max: int = None


class Recommender:
    def __init__(self, kb, logger, data_dir=None):
        self.kb = kb
        self.logger = logger
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "dataset")
        self.profiles = {}
        self._profile_lock = threading.RLock()
        self.films = {}
        self.value_labels = {name: {} for name in FEATURES}
        self._matcher = {}
        self._build_film_index()
        self._load_ratings()
        self._build_matcher()
        self._build_idf()

    def _build_film_index(self):
        graph = self.kb.g
        film_ids = {str(film) for film in self.kb.films}
        attrs = {qid: {name: set() for name in FEATURES} for qid in film_ids}
        years = {}

        for name, (pid, _) in FEATURES.items():
            predicate = URIRef(WDT + pid)
            for subject, value in graph.subject_objects(predicate):
                qid = str(subject)
                if qid not in film_ids:
                    continue
                label = str(self.kb.label.get(value, value)).strip()
                key = key_of(label)
                if key:
                    attrs[qid][name].add(key)
                    self.value_labels[name].setdefault(key, label)

        for subject, value in graph.subject_objects(YEAR_PREDICATE):
            qid = str(subject)
            if qid not in film_ids:
                continue
            match = YEAR_RX.search(str(value))
            if match:
                years[qid] = int(match.group(1))

        for qid in film_ids:
            title = self.kb.label.get(URIRef(qid), qid.rsplit("/", 1)[-1])
            self.films[qid] = Film(qid, title, attrs[qid], years.get(qid))
        self.logger.info("Indexed recommendation attributes for %d films", len(self.films))

    def _load_ratings(self):
        item_path = os.path.join(self.data_dir, "item_ratings.csv")
        user_path = os.path.join(self.data_dir, "user_ratings.csv")
        item_ratings = {}
        if os.path.exists(item_path):
            with open(item_path, encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    try:
                        item_ratings[row["item_id"]] = float(row["rating"])
                    except (KeyError, TypeError, ValueError):
                        self.logger.warning("Skipping invalid item rating row: %r", row)
        else:
            self.logger.warning("No item ratings file at %s", item_path)

        rating_totals = Counter()
        rating_counts = Counter()
        if os.path.exists(user_path):
            with open(user_path, encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    try:
                        qid = row["item_id"]
                        rating_totals[qid] += float(row["rating"])
                        rating_counts[qid] += 1
                    except (KeyError, TypeError, ValueError):
                        self.logger.warning("Skipping invalid user rating row: %r", row)
        else:
            self.logger.warning("No user ratings file at %s", user_path)

        for qid, film in self.films.items():
            count = rating_counts[qid]
            film.popularity = count
            film.rating = item_ratings.get(
                qid, rating_totals[qid] / count if count else None
            )
        self.logger.info(
            "Loaded ratings for %d films and popularity counts for %d films",
            len(item_ratings), len(rating_counts),
        )

    def _build_matcher(self):
        aliases = {
            "genre": {
                "science fiction": ("sci fi", "sci-fi", "scifi"),
                "science fiction film": ("sci fi", "sci-fi", "scifi"),
            },
        }
        for feature, labels in self.value_labels.items():
            for key, label in labels.items():
                options = {key}
                if feature == "genre" and key.endswith(" film"):
                    options.add(key[:-5])
                options.update(aliases.get(feature, {}).get(key, ()))
                for option in options:
                    if len(option) >= 3:
                        node = self._matcher
                        for token in option.split():
                            node = node.setdefault(token, {})
                        node.setdefault(None, []).append((feature, key, label))

    def _build_idf(self):
        total = max(len(self.films), 1)
        self.idf = {}
        for feature in FEATURES:
            counts = Counter(value for film in self.films.values() for value in film.attrs[feature])
            self.idf[feature] = {
                value: math.log((total + 1) / (count + 1)) + 1
                for value, count in counts.items()
            }

    def has_profile(self, conversation_id):
        with self._profile_lock:
            return conversation_id in self.profiles

    def is_follow_up(self, text, entities, conversation_id):
        with self._profile_lock:
            if conversation_id not in self.profiles:
                return False
        if self._mentioned_values(text):
            return True
        if self._film_ids(entities) and (self._liked_film_reference(text) or SEEN_FILM_RX.search(text)):
            return True
        return bool(re.search(r"\b(more|another|again|different|similar|else)\b", text, re.I))

    def is_preference_statement(self, text, entities):
        return bool(
            self._mentioned_values(text)
            or (
                self._film_ids(entities)
                and (self._liked_film_reference(text) or SEEN_FILM_RX.search(text))
            )
        )

    def recommend(self, text, entities, conversation_id=None):
        with self._profile_lock:
            return self._recommend_locked(text, entities, conversation_id)

    def _recommend_locked(self, text, entities, conversation_id):
        profile = self.profiles.setdefault(conversation_id, Profile())
        mentioned = self._mentioned_values(text)
        for feature, value, label, negative in mentioned:
            if negative:
                profile.avoided[feature].add(value)
                profile.preferences[feature].discard(value)
                profile.required[feature].discard(value)
            else:
                profile.preferences[feature].add(value)
                profile.required[feature].add(value)
                profile.avoided[feature].discard(value)

        named_films = self._film_ids(entities)
        profile.excluded.update(named_films)
        if self._liked_film_reference(text):
            for qid in named_films:
                film = self.films[qid]
                for feature, values in film.attrs.items():
                    profile.preferences[feature].update(values)

        year_range = self._year_range(text)
        if year_range:
            profile.year_min, profile.year_max = year_range

        constraints = self._constraints(profile)
        candidates = [
            film for qid, film in self.films.items()
            if qid not in profile.excluded
        ]
        matches = self._apply_constraints(candidates, constraints)
        relaxed = []
        for constraint in constraints:
            if matches:
                break
            relaxed.append(constraint["description"])
            remaining = [item for item in constraints if item is not constraint]
            matches = self._apply_constraints(candidates, remaining)
            constraints = remaining

        if not matches:
            return "Sorry, I couldn't find any eligible movies in the available film data."

        ranked = sorted(
            matches,
            key=lambda film: self._score(film, profile),
            reverse=True,
        )[:3]
        lines = [f"Here are {len(ranked)} movies you may like:"]
        for film in ranked:
            lines.append(f"{len(lines)}. {film.title} — {self._reason(film, profile)}")
        if relaxed:
            lines.append("I relaxed these filters because no movies matched all of them: "
                         + "; ".join(relaxed) + ".")
        question = self._next_question(matches, profile)
        if question:
            lines.append("A useful next question: " + question)
        return "\n".join(lines)

    def _film_ids(self, entities):
        result = set()
        for entity in entities or []:
            for qid in entity.get("entity_ids", []):
                if qid in self.films:
                    result.add(qid)
        return result

    @staticmethod
    def _liked_film_reference(text):
        normalized = normalize(text)
        return bool(
            LIKED_FILM_RX.search(text)
            and not re.search(r"\b(?:don t|do not|not)\s+like\b", normalized)
        )

    def _mentioned_values(self, text):
        normalized = normalize(text)
        tokens = list(re.finditer(r"\w+", normalized))
        words = [token.group() for token in tokens]
        matches = []
        index = 0
        while index < len(words):
            node = self._matcher
            best = None
            best_end = index
            end = index
            while end < len(words) and words[end] in node:
                node = node[words[end]]
                end += 1
                if None in node:
                    best = node[None]
                    best_end = end
            if best is None:
                index += 1
                continue
            context_start = max(0, tokens[index].start() - 70)
            context = normalized[context_start:tokens[index].start()].rsplit(" but ", 1)[-1]
            negative = bool(NEGATIVE_RX.search(context))
            matches.extend((feature, value, label, negative) for feature, value, label in best)
            index = best_end
        return matches

    @staticmethod
    def _year_range(text):
        normalized = normalize(text)
        decade = DECADE_RX.search(normalized)
        if decade:
            start = int(decade.group(1) + "0")
            return start, start + 9
        match = YEAR_RANGE_RX.search(normalized)
        if match:
            first, last = int(match.group(1)), int(match.group(2))
            return min(first, last), max(first, last)
        match = YEAR_BOUND_RX.search(normalized)
        if not match:
            return None
        direction, raw_year = match.groups()
        year = int(raw_year)
        if direction in ("before", "earlier than"):
            return None, year - 1
        if direction in ("after", "later than"):
            return year + 1, None
        if direction == "since":
            return year, None
        return year, year

    @staticmethod
    def _constraints(profile):
        constraints = []
        for feature, values in profile.required.items():
            if values:
                labels = ", ".join(sorted(values))
                constraints.append({
                    "description": f"{FEATURE_NAMES[feature]}: {labels}",
                    "match": lambda film, f=feature, v=set(values): bool(film.attrs[f] & v),
                    "priority": RELAX_PRIORITY[feature],
                })
        for feature, values in profile.avoided.items():
            if values:
                labels = ", ".join(sorted(values))
                constraints.append({
                    "description": f"avoiding {FEATURE_NAMES[feature]}: {labels}",
                    "match": lambda film, f=feature, v=set(values): not bool(film.attrs[f] & v),
                    "priority": 6,
                })
        if profile.year_min is not None or profile.year_max is not None:
            low, high = profile.year_min, profile.year_max
            description = "release year"
            if low is not None and high is not None:
                description += f" {low}-{high}"
            elif low is not None:
                description += f" from {low}"
            else:
                description += f" before {high + 1}"
            constraints.append({
                "description": description,
                "match": lambda film, lo=low, hi=high: (
                    film.year is not None and (lo is None or film.year >= lo)
                    and (hi is None or film.year <= hi)
                ),
                "priority": 4,
            })
        return sorted(constraints, key=lambda item: item["priority"])

    @staticmethod
    def _apply_constraints(candidates, constraints):
        return [film for film in candidates if all(item["match"](film) for item in constraints)]

    def _baseline_score(self, film):
        rating_score = min(max(film.rating / 5, 0), 1) if film.rating is not None else 0.5
        popularity_score = min(math.log1p(film.popularity) / math.log(101), 1)
        return 0.65 * rating_score + 0.35 * popularity_score

    def _preference_score(self, film, profile):
        active = [(feature, values) for feature, values in profile.preferences.items() if values]
        total_weight = sum(FEATURES[feature][1] for feature, _ in active)
        if not total_weight:
            return 0.0
        score = 0.0
        for feature, values in active:
            weights = self.idf[feature]
            total = sum(weights.get(value, 1.0) for value in values)
            overlap = film.attrs[feature] & values
            matched = sum(weights.get(value, 1.0) for value in overlap)
            score += FEATURES[feature][1] * (matched / total if total else 0.0)
        return score / total_weight

    def _score(self, film, profile):
        preference = self._preference_score(film, profile)
        if not any(profile.preferences.values()):
            return self._baseline_score(film)
        return 0.78 * preference + 0.22 * self._baseline_score(film)

    def _reason(self, film, profile):
        reasons = []
        for feature, _ in FEATURES.items():
            matched = film.attrs[feature] & profile.preferences.get(feature, set())
            if matched:
                label = self.value_labels[feature].get(sorted(matched)[0], sorted(matched)[0])
                reasons.append(f"matches your {FEATURE_NAMES[feature]} preference ({label})")
            if len(reasons) == 2:
                break
        if film.rating is not None:
            rating = f"rated {film.rating:.1f}/5"
            if film.popularity:
                rating += f" by {film.popularity} users"
            reasons.append(rating)
        elif film.popularity:
            reasons.append(f"popular with {film.popularity} users")
        if not reasons:
            reasons.append("available in the movie catalog")
        return "; ".join(reasons) + "."

    def _next_question(self, candidates, profile):
        choices = []
        for feature, values in profile.preferences.items():
            if values:
                choices.append(feature)
        if profile.year_min is not None or profile.year_max is not None:
            choices.append("decade")

        options = {}
        for feature in FEATURES:
            if feature in choices:
                continue
            counts = Counter(value for film in candidates for value in film.attrs[feature])
            if counts:
                options[feature] = counts
        if "decade" not in choices:
            counts = Counter(
                f"{(film.year // 10) * 10}s"
                for film in candidates if film.year is not None
            )
            if counts:
                options["decade"] = counts
        if not options:
            return None

        weights = {"genre": 0.50, "director": 0.20, "cast": 0.18, "country": 0.12, "decade": 0.15}
        feature, counts = max(
            options.items(),
            key=lambda item: weights[item[0]] * self._entropy(item[1]),
        )
        examples = [
            self.value_labels[feature].get(value, value)
            for value, _ in counts.most_common(3)
        ] if feature != "decade" else [value for value, _ in counts.most_common(3)]
        if feature == "decade":
            examples = [f"the {value}" for value in examples]
            question = "What decade are you in the mood for"
        else:
            question = {
                "genre": "Which genres do you enjoy",
                "director": "Do you have a preferred director",
                "cast": "Are there any actors you'd like to see",
                "country": "Would you prefer films from a particular country",
            }[feature]
        if examples:
            question += ", for example " + ", ".join(examples[:-1])
            if len(examples) > 1:
                question += " or "
            question += examples[-1]
        return question + "?"

    @staticmethod
    def _entropy(counts):
        total = sum(counts.values())
        return -sum((count / total) * math.log(count / total) for count in counts.values())
