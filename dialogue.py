"""Multi-turn recommendation dialogue: state tracking and dialogue policy.

Per chat room we keep the user's preferences (the slots), what we already showed and the last question we
asked. The LLM says what kind of message came in (the dialogue act) and which slots it sets; the policy then
answers, asks one clarifying question, or recommends.
"""
import random
import re
import threading
from dataclasses import dataclass, field

from qa import SKIP
from recommender import PEOPLE, Prefs
from slots import LIKE_RX, SlotReader
from textutils import join_and, key_of

N_PICKS = 3
# only used to tell which parts of a mixed message are about movies (for the guardrails)
# a message asking for suggestions on its own terms ("can you recommend ...") starts a new search
REQUEST_RX = re.compile(r"\b(recommend\w*|suggest\w*|what (should|could|can|would) i watch|what else|similar (films|movies)|"
                        r"something (like|similar))\b", re.I)
ACTING_RX = re.compile(r"\b(act|acts|acted|acting|actor|actors|actress|star|stars|starring|starred|plays?|played)\b",
                       re.I)
REC_CUES = re.compile(r"\b(recommend\w*|suggest\w*|watch|movies? like|films? like|similar)\b", re.I)
CONTENT = ("liked_films", "disliked_films", "seen_films", "genres", "not_genres", "people", "not_people",
           "country", "studio", "year_from", "year_to", "award", "franchises", "order")
SEARCH_ACTS = ("recommend", "refine", "answer", "more", "different", "restart")
CHAT_ACTS = ("accept", "pick_for_me", "why", "seen_all", "thanks", "presence")


@dataclass
class Room:
    prefs: Prefs = field(default_factory=Prefs)
    last_bot: str = None
    last_picks: list = field(default_factory=list)
    question: tuple = None          # (kind, value) of the question we asked last
    asked: set = field(default_factory=set)
    explained: bool = False
    active: bool = False
    missing: list = field(default_factory=list)
    understood: tuple = None        # (message, slots) read for routing, reused when handling it
    text: str = ""                  # the message being handled
    stated: set = field(default_factory=set)   # preferences set by the latest message (never dropped first)


class Dialogue:
    def __init__(self, recommender, entities, logger, use_llm=True):
        self.rec = recommender
        self.entities = entities
        self.logger = logger
        self.reader = SlotReader(logger, use_llm=use_llm)
        self.rooms = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ entry points

    def room(self, room_id):
        with self.lock:
            return self.rooms.setdefault(room_id, Room())

    def is_active(self, room_id):
        room = self.rooms.get(room_id)
        return bool(room and room.active)

    def understand(self, text, room_id):
        room = self.room(room_id)
        if room.understood and room.understood[0] == text:
            return room.understood[1]
        slots = self.reader.read(text, room.last_bot)
        if self.reader.model is None:
            self._rule_slots(text, slots)
        else:
            self._linker_backup(text, slots)
        self._negated_genres(text, slots)
        if slots.get("country"):
            # the model sometimes copies a country from our own last message
            target = self.rec.resolve_country(slots["country"])
            words = key_of(text).split()
            grams = words + [" ".join(words[i:i + 2]) for i in range(len(words) - 1)]
            if not target or not any(self.rec.resolve_country(g) & target for g in grams):
                slots.pop("country")
        slots["mentioned"] = [u for e in self.entities.recognise(text) for u in e["entity_ids"][:1]
                              if u in self.rec.films]
        self.logger.info(f"Slots after checks: {slots}")
        room.understood = (text, slots)
        return slots

    def wants(self, text, room_id):
        # is this message part of a recommendation conversation?
        slots = self.understand(text, room_id)
        if slots["act"] in ("question", "other"):
            # "what about <films>?" in the middle of a recommendation chat
            return self.is_active(room_id) and len(slots.get("mentioned", [])) > 0
        if self.is_active(room_id):
            return True
        return slots["act"] in ("recommend", "refine") or self._has_content(slots)

    def handle(self, text, room_id):
        room = self.room(room_id)
        slots = self.understand(text, room_id)
        room.understood = None
        act = slots["act"]
        if room.question and room.question[0] in ("person", "focus", "period") and not self._has_content(slots) \
                and act in ("refine", "accept", "other", "recommend", "more", "thanks"):
            # a short reply right after our question ("sure", "just recommend") answers it
            slots["act"] = "answer"
        elif act not in ("recommend", "restart") and self._has_content(slots) and (
                not room.active or REQUEST_RX.search(text) or len(slots.get("liked_films", [])) >= 2):
            # a request with its own preferences, or a new set of liked films, starts a new search
            slots["act"] = "recommend"
        if slots["act"] in ("question", "other") and not self._has_content(slots):
            if room.active and slots.get("mentioned"):
                room.text = text
                reply = self._about_films(room, slots["mentioned"])
                room.last_bot = reply
                return reply
            return None
        room.active = True
        room.text = text
        reply = self._step(room, slots, text)
        room.last_bot = reply
        return reply

    # ------------------------------------------------------------------ state tracking

    @staticmethod
    def _has_content(slots):
        return any(slots.get(f) for f in CONTENT)

    def _rule_slots(self, text, slots):
        # no model: films and people from the entity linker, genres and countries from the graph's own words
        for e in self.entities.recognise(text):
            if any(u in self.rec.films for u in e["entity_ids"]):
                slots.setdefault("liked_films", []).append(e["text"])
            elif self.rec.resolve_person(e["text"]):
                slots.setdefault("people", []).append(e["text"])
        words = key_of(text).split()
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                chunk = " ".join(words[i:i + n])
                if self.rec.resolve_genre(chunk):
                    slots.setdefault("genres", []).append(chunk)
                elif self.rec.resolve_country(chunk) and n == 1:
                    slots["country"] = chunk

    def _linker_backup(self, text, slots):
        # names the model missed or put in the wrong slot, found by the entity linker in the message itself
        named = {key_of(x) for f in ("liked_films", "disliked_films", "seen_films", "people", "not_people")
                 for x in slots.get(f, [])}
        if slots["act"] not in CHAT_ACTS:
            for e in self.entities.recognise(text):
                key = key_of(e["text"])
                if key in named or any(key in n or n in key for n in named if n):
                    continue
                before = text[max(0, e["char_start"] - 25):e["char_start"]].lower()
                negative = re.search(r"\b(no|not|without|except|hate|hated|didn ?t like|don ?t like)\b", before)
                if self.rec.is_person(e["text"]) and self.rec.resolve_person(e["text"]):
                    slots.setdefault("not_people" if negative else "people", []).append(e["text"])
                elif any(u in self.rec.films for u in e["entity_ids"]) and LIKE_RX.search(text) and not negative:
                    slots.setdefault("liked_films", []).append(e["text"])
        # a list of titles after "I liked / enjoyed / watched": each item that is exactly a film title counts
        m = re.search(r"\b(?:like|liked|love|loved|enjoy|enjoyed|adore|adored|watched|saw|seen|fan of|favou?rites? (?:are|were))"
                      r"\s+(.+?)(?:(?<!\bvs)(?<!\bMr)(?<!\bDr)(?<!\bSt)[.?!]\s|[.?!]?$|,?\s+(?:and|but|so)\s+(?:i|it|they|can|could|what|would|please)\b|,\s*(?:can|could|what|would|please)\b)",
                      text, re.I)
        if m and slots["act"] not in CHAT_ACTS:
            items = [x.strip(" .,!?\"'") for x in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1))]
            have = {key_of(t) for f in ("liked_films", "disliked_films", "seen_films") for t in slots.get(f, [])}
            found = [x for x in items if x and key_of(x) not in have and self.rec.title_keys.get(key_of(x))]
            if len(found) + len(slots.get("liked_films", [])) >= 2 or (found and len(items) == 1):
                slots["liked_films"] = slots.get("liked_films", []) + found
        # film series, franchises and characters by name ("spiderman", "avengers")
        words = key_of(text).split()
        franchises = set()
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                chunk = " ".join(words[i:i + n])
                if n == 1 and (chunk in SKIP or len(chunk) < 4):
                    continue
                if self.rec.resolve_franchise(chunk):
                    franchises.add(chunk)
        if franchises and slots["act"] not in CHAT_ACTS:
            slots["franchises"] = sorted(franchises, key=len, reverse=True)[:2]
            # "the avengers movies" means the series; "I liked Avatar" means the one film with that title
            norm = key_of(text)
            as_group = {f for f in franchises if re.search(
                rf"(\b{f}\s+(movies|films|ones|series|franchise|saga)\b|\bwith (the )?{f}\b|\bof (the )?{f}\b(?!\s+and)|"
                rf"\b{f} in it\b)", norm)}
            titles = {key_of(t) for t in slots.get("liked_films", [])}
            slots["franchises"] = [f for f in slots["franchises"] if f in as_group
                                   or not self.rec.title_keys.get(key_of(f)) and key_of(f) not in titles]
            slots["liked_films"] = [t for t in slots.get("liked_films", []) if key_of(t) not in as_group]
            for f in ("franchises", "liked_films"):
                if not slots[f]:
                    slots.pop(f)
        # genres and countries the model missed, looked up in the graph's own vocabulary; words that are part
        # of a title or a name found above don't count ("Star Wars" is no war film)
        if slots["act"] in SEARCH_ACTS:
            rest = key_of(text)
            for f in ("liked_films", "disliked_films", "seen_films", "people", "not_people", "franchises"):
                for name in slots.get(f, []):
                    rest = rest.replace(key_of(name), " ")
            for e in self.entities.recognise(text):
                rest = rest.replace(key_of(e["text"]), " ")
            words = rest.split()
            for n in (3, 2, 1):
                for i in range(len(words) - n + 1):
                    chunk = " ".join(words[i:i + n])
                    if chunk in SKIP or chunk in ("short", "film", "movie", "movies", "films", "family") or len(chunk) < 4:
                        continue
                    if not slots.get("genres") and self.rec.resolve_genre(chunk):
                        slots["genres"] = [chunk]
                    if n == 1 and not slots.get("country") and self.rec.resolve_country(chunk) \
                            and not self.rec.resolve_genre(chunk):
                        slots["country"] = chunk
        # a genre slot holding a person's name ("directed by X") is dropped; the person was added above
        slots["genres"] = [g for g in slots.get("genres", []) if self.rec.resolve_genre(g)
                           or self.rec.resolve_country(g)]
        if not slots["genres"]:
            slots.pop("genres")

    @staticmethod
    def _negated_genres(text, slots):
        # a genre right after a negation is no requirement: "even if they are not comedies" drops it,
        # "no comedies" / "I don't like comedies" excludes it
        low, keep = text.lower(), []
        for g in slots.get("genres", []):
            anchor = (key_of(g).split() or [""])[0][:6]
            m = re.search(rf"\b{re.escape(anchor)}", low) if anchor else None
            before = low[max(0, m.start() - 35):m.start()] if m else ""
            if m and re.search(r"\b(no|not|without|except|isn.?t|aren.?t|never|don.?t like|hate)\b", before):
                if not re.search(r"even (if|though)|don.?t (mind|care)|doesn.?t matter|not necessarily|not just", before):
                    slots.setdefault("not_genres", []).append(g)
            else:
                keep.append(g)
        if keep:
            slots["genres"] = keep
        else:
            slots.pop("genres", None)

    def _apply(self, room, slots):
        p, rec = room.prefs, self.rec
        act = slots["act"]
        if act == "restart" or (act == "recommend" and self._has_content(slots)) or \
                (room.question and room.question[0] == "different" and self._has_content(slots)):
            # a new search replaces the old preferences; what was seen or shown stays excluded
            room.prefs = p = Prefs(disliked=p.disliked, seen=p.seen | set(p.liked), shown=p.shown)
            room.asked, room.explained, room.last_picks = set(), False, []

        room.stated = set()
        # names the model put in the wrong slot are moved by what the graph says they are
        liked_titles = []
        for title in slots.get("liked_films", []):
            if rec.is_person(title) or (not rec.resolve_title(title) and rec.resolve_person(title)):
                slots.setdefault("people", []).append(title)
            else:
                liked_titles.append(title)
        genre_words = []
        for g in slots.get("genres", []):
            if rec.resolve_genre(g):
                genre_words.append(g)
            elif rec.resolve_country(g):
                slots["country"] = g
        if liked_titles:
            found = rec.resolve_titles(liked_titles)
            room.missing = [t for t in liked_titles if not rec.resolve_title(t)]
            p.liked = list(dict.fromkeys(p.liked + found))
        for title in slots.get("disliked_films", []):
            uri = rec.resolve_title(title)
            if uri:
                p.disliked.add(uri)
                if uri in p.liked:
                    p.liked.remove(uri)
        for title in slots.get("seen_films", []):
            uri = rec.resolve_title(title)
            if uri:
                p.seen.add(uri)
        genres = {rec.resolve_genre(g) for g in genre_words} - {None}
        if genres:
            p.genres = genres if act == "refine" and p.genres else p.genres | genres
            room.stated.add("genre")
        not_genres = {rec.resolve_genre(g) for g in slots.get("not_genres", [])} - {None}
        p.not_genres |= not_genres
        p.genres -= not_genres
        acting = ACTING_RX.search(room.text or "")
        people = set(rec.resolve_people(slots.get("people", []), "cast" if acting else None))
        if people:
            p.people |= people
            room.stated |= {f"person:{u}" for u in people}
            for u in people:
                if acting and len(people) == len(slots.get("people", [])):
                    p.roles[u] = "cast"   # "starring X": X as an actor, not as a director
                else:
                    p.roles.pop(u, None)
        not_people = {rec.resolve_person(x) for x in slots.get("not_people", [])} - {None}
        p.not_people |= not_people
        p.people -= not_people
        if slots.get("country") and rec.resolve_country(slots["country"]):
            p.countries = rec.resolve_country(slots["country"])
            room.stated.add("country")
        if slots.get("studio") and rec.resolve_studio(slots["studio"]):
            p.studios = rec.resolve_studio(slots["studio"])
        if "year_from" in slots or "year_to" in slots:
            p.year_from, p.year_to = slots.get("year_from"), slots.get("year_to")
            room.stated.add("period")
        if slots.get("award") is True:
            p.award = True
        if slots.get("franchises"):
            p.franchises = set().union(*(rec.resolve_franchise(f) for f in slots["franchises"]))
            room.stated.add("franchise")
        if slots.get("order"):
            p.order = slots["order"]

    def _answer_question(self, room, slots, text):
        # what the user's answer means for the question we asked last
        kind, value = room.question
        p = room.prefs
        yes = slots.get("yes")
        if kind == "period" and not re.search(r"\d", text):
            # our question offered "after 2000" or "before 2000": map the answer onto those two options
            newer = re.search(r"\b(new|newer|newest|recent|latest|modern|current|contemporary)\b", text, re.I)
            older = re.search(r"\b(old|older|oldest|classic|classics|vintage|retro)\b", text, re.I)
            if newer and not older:
                p.year_from, p.year_to = 2000, None
            elif older and not newer:
                p.year_from, p.year_to = None, 1999
        if kind == "person" and yes is not False:
            p.people = {value}
            p.roles = {value: "cast"}
            room.stated.add(f"person:{value}")
        elif kind == "focus":
            choice = slots.get("choice")
            if choice not in (1, 2):
                # no number given: see whether the answer names one of the two options
                norm = f" {key_of(text)} "

                def named(w):
                    # the option's word, not right after a negation ("even if he didn't win an award")
                    i = norm.find(f" {w} ")
                    return i >= 0 and not re.search(r"\b(not|no|didnt|didn t|dont|don t|doesnt|without|never)\b(\s+\w+){0,3}\s*$",
                                                    norm[max(0, i - 30):i])
                hits = [i + 1 for i, (_, v, words) in enumerate(value) if any(named(w) for w in words)]
                choice = hits[0] if len(hits) == 1 else None
                if choice is None and yes:
                    choice = 1   # "yes" to an either-or question: the first, more specific option
            if choice in (1, 2):
                self._focus(p, *value[choice - 1][:2])
                room.stated.add("focus")
        elif kind == "more" and yes is not False:
            slots["act"] = "more"

    def _focus(self, p, feature, v):
        # turn one shared attribute of the liked films into a filter
        if feature == "genre_decade":
            self._focus(p, "genre", v[0])
            self._focus(p, "decade", v[1])
        elif feature == "genre_any":
            self._focus(p, "genre", v)
        elif feature == "award":
            p.awards = {v}
        elif feature in PEOPLE:
            p.people = {v}
        elif feature in ("series", "characters"):
            p.franchises = {(feature, v)}
        elif feature == "genre":
            key = self._genre_key(v)
            if key:
                p.genres = {key}
        elif feature == "country":
            p.countries = {v}
        elif feature == "decade":
            start = int(v[:4])
            p.year_from, p.year_to = start, start + 9

    def _genre_key(self, value):
        name = key_of(self.rec.label(value) or "")
        for k in (re.sub(r" film$", "", name), name):
            if k in self.rec.genre_values:
                return k
        return None

    # ------------------------------------------------------------------ dialogue policy

    def _step(self, room, slots, text):
        act = slots["act"]
        p = room.prefs

        # messages that react to the last suggestions don't need new films
        if act == "presence":
            question = room.last_bot if room.last_bot and room.last_bot.rstrip().endswith("?") else None
            return "Yes, I'm here! " + (question or "What kind of movie would you like to watch?")
        if act == "thanks" and not self._has_content(slots):
            room.question = None
            return random.choice(["You're welcome! Enjoy the movies, and tell me if you'd like more suggestions.",
                                  "Glad I could help. Enjoy!"])
        if act == "why" and room.last_picks:
            return self._explain(room)
        if act == "pick_for_me" and room.last_picks:
            return self._pick_one(room, text)
        if act == "accept" and room.last_picks:
            return self._accept(room, slots, text)
        if act == "different" and not self._has_content(slots):
            room.question = ("different", None)
            return random.choice([
                "No problem! What should be different: the genre, the time period, or can you name a movie you "
                "enjoyed?",
                "Sure. What would you like instead, another genre, another decade, or something like a movie you "
                "love?"])
        if act == "seen_all" and room.last_picks:
            p.seen |= set(room.last_picks)
            person = self.rec.frequent_person(room.last_picks, p)
            if person and ("person", person) not in room.asked:
                room.asked.add(("person", person))
                room.question = ("person", person)
                name = self.rec.label(person)
                return random.choice([f"Got it! {name} is in most of those. Do you like {name}?",
                                      f"Fair enough. Many of those star {name}. Would you like more films with {name}?"])

        # everything else updates the search
        asked_before = room.question
        before = (set(p.genres), set(p.people), set(p.countries), p.year_from, p.year_to)
        self._apply(room, slots)
        if asked_before and act == "answer":
            self._answer_question(room, slots, text)
        p = room.prefs
        self.logger.info(f"Prefs: liked={[self.rec.films[u].title for u in p.liked if u in self.rec.films]} "
                         f"genres={sorted(p.genres)} people={[self.rec.label(u) for u in p.people]} "
                         f"years={p.year_from}-{p.year_to} stated={sorted(room.stated)}")
        narrowed = before != (set(p.genres), set(p.people), set(p.countries), p.year_from, p.year_to)
        room.question = None
        act = slots["act"]

        # the user turned down or narrowed the last suggestions: keep the ones that still fit
        if room.last_picks and act in ("refine", "answer"):
            rejected = any(u in p.seen | p.disliked for u in room.last_picks)
            if rejected or narrowed:
                left = [u for u in room.last_picks if self.rec.fits(u, p)]
                if 0 < len(left) < len(room.last_picks):
                    extra = []
                    if len(left) < N_PICKS:
                        more = self.rec.recommend(p, n=N_PICKS - len(left), keep=room.stated)
                        extra = [] if more.dropped else [f.uri for f, _ in more.picks]
                    room.last_picks = left + extra
                    p.shown |= set(extra)
                    titles = join_and(self._title(self.rec.films[u]) for u in room.last_picks)
                    return random.choice([f"Then I'd go with {titles}.", f"In that case, {titles} should suit you."])

        notes = []
        if slots.get("max_minutes"):
            notes.append("I don't have running times in my data, so I can't filter by length.")
        if room.missing:
            notes.append(f"I couldn't find {join_and(room.missing)} in my movie data.")
            room.missing = []

        if p.empty():
            room.question = ("genre", None)
            room.asked.add("genre")
            return " ".join(notes + [random.choice([
                "Happy to help! What kind of movie are you in the mood for, for example a comedy, a thriller or an "
                "animated film? You can also name a few movies you liked.",
                "Sure! Tell me a genre you enjoy, or a couple of movies you liked, and I'll find something similar.",
            ])])

        # liked films: suggest some right away, then ask one question built from what they share
        if len(p.liked) >= 2 and "focus" not in room.asked and act != "more":
            lead, question = self._focus_question(room)
            result = self.rec.recommend(p, n=N_PICKS, keep=room.stated)
            if result.picks:
                room.last_picks = [film.uri for film, _ in result.picks]
                p.shown |= set(room.last_picks)
                body = self._recommendation_text(room, result, just_explained=bool(lead), ask=question is None)
                return " ".join(notes + [x for x in (lead, body, question) if x])

        # only a broad genre so far: one question narrows it down a lot
        broad = p.genres and not (p.liked or p.people or p.countries or p.studios or p.franchises
                                  or p.year_from or p.year_to)
        if broad and "period" not in room.asked and not room.last_picks and act != "more" \
                and not (asked_before and asked_before[0] == "period"):
            result = self.rec.recommend(p, n=N_PICKS, keep=room.stated)
            if result.picks:
                room.asked.add("period")
                room.question = ("period", None)
                room.last_picks = [film.uri for film, _ in result.picks]
                p.shown |= set(room.last_picks)
                genre = join_and(sorted(self._genre_name(g) for g in p.genres))
                titles = join_and(self._title(f) for f, _ in result.picks)
                return " ".join(notes + [random.choice([
                    f"Sure! Some popular {genre} movies are {titles}. Do you prefer newer ones (after 2000) or "
                    f"older ones (before 2000)?",
                    f"Good choice. How about {titles}? Or are you in the mood for something more recent, or an "
                    f"older classic?",
                ])])

        result = self.rec.recommend(p, n=N_PICKS, keep=room.stated)
        if not result.picks:
            return " ".join(notes + ["Sorry, I couldn't find any movie that fits. Could you tell me a bit more, "
                                     "for example a genre or a movie you liked?"])
        room.last_picks = [film.uri for film, _ in result.picks]
        p.shown |= set(room.last_picks)
        return " ".join(notes + [self._recommendation_text(room, result)])

    def _focus_question(self, room):
        # "Both are Nolan science fiction films. More of Nolan's work, or science fiction in general?"
        room.asked.add("focus")
        shared = self.rec.shared_attributes(room.prefs.liked)
        if not shared:
            return None, None
        # the person side: directors, writers and series first; an actor only if they made many films
        order = ("director", "writer", "series", "composer", "costume", "cast")
        people = [(f, v) for f, v, _ in shared if f in order and self.rec.label(v)
                  and (f != "cast" or self.rec.credits(v) >= 15)]
        people_side = min(people, key=lambda x: order.index(x[0])) if people else None
        content_side = next(((f, v) for f, v, _ in shared if f in ("genre", "country", "decade")
                             and (f == "decade" or self.rec.label(v))), None)
        summary = self.rec.shared_summary(shared)
        if not summary:
            return None, None
        room.explained = True
        lead = f"Those movies have something in common: {summary}."
        decade = next((v for f, v, _ in shared if f == "decade"), None)
        genre = next((v for f, v, _ in shared if f == "genre" and self.rec.label(v)), None)
        crew = next(((f, v) for f, v in people if f in ("costume", "composer")), None)
        if any(f in ("director", "writer", "series") for f, _ in people):
            crew = None   # a shared director or series says more than a shared crew member
        award = self.rec.role_award(shared, crew[0]) if crew else None
        if award:
            # a crew member and their award: all their films, or the award-winning ones in general
            options = [crew, ("award", award)]
        elif people_side and content_side:
            options = [people_side, content_side]
        elif not people_side and genre and decade:
            # same genre and decade: that decade only, or the genre from any time
            options = [("genre_decade", (genre, decade)), ("genre_any", genre)]
        else:
            return lead, None   # only one kind of link: the usual "more like these?" ending
        a, b = self._option_text(*options[0]), self._option_text(*options[1], general=True)
        room.question = ("focus", [o + (self._option_words(*o),) for o in options])
        return lead, random.choice([f"Would you like more {a}, or {b}?", f"Are you after more {a}, or {b}?"])

    def _option_text(self, feature, value, general=False):
        if feature == "genre_decade":
            return f"{self._option_text('genre', value[0])} from the {value[1]}"
        if feature == "genre_any":
            return f"{self._option_text('genre', value)} from any period"
        if feature == "award":
            text = f"movies that won or were nominated for the {self.rec.label(value)}"
            return text + " in general" if general else text
        name = value if feature == "decade" else self.rec.label(value)
        text = {
            "director": f"movies directed by {name}", "writer": f"movies written by {name}",
            "costume": f"movies with costumes by {name}", "composer": f"movies with music by {name}",
            "cast": f"movies with {name}", "photography": f"movies shot by {name}",
            "editor": f"movies edited by {name}", "producer": f"movies produced by {name}",
            "series": f"movies from {name}", "country": f"movies from {self.rec.place(value)}",
            "decade": f"movies from the {name}",
            "genre": f"{re.sub(r' film$', '', name)} movies",
        }.get(feature, name)
        return text + " in general" if general else text

    def _option_words(self, feature, value):
        # words that show which option an answer picks, if the model gives no number
        if feature == "genre_decade":
            return [value[1], value[1][:4], value[1][2:]]   # "2010s", "2010", "10s"
        if feature == "award":
            return ["award", "awards", "oscar", "oscars", "won", "winning", "nominated"]
        if feature == "genre_any":
            return ["any", "whenever", "doesnt matter", "dont mind", "all time", "every"]
        name = value if feature == "decade" else (self.rec.label(value) or "")
        words = [w for w in key_of(re.sub(r" film$", "", name)).split() if len(w) > 3 and w not in SKIP]
        if feature in PEOPLE:
            words += ["he", "she", "his", "her", "him"]   # "the movies she worked on"
        return words or [key_of(name)]

    def _pick_one(self, room, text):
        norm = key_of(text)
        named = [u for u in room.last_picks if key_of(self.rec.films[u].title) in norm]
        options = named or room.last_picks
        best = max(options, key=lambda u: self.rec.popularity(self.rec.films[u]))
        film = self.rec.films[best]
        why = self.rec.reason(film, room.prefs, self.rec.shared_attributes(room.prefs.liked))
        room.question = ("more", None)
        if why and why != "popular and highly rated":
            return f"If I had to pick one, I'd go with {self._title(film)} ({why}). It's also the most popular of them."
        return f"If I had to pick one, I'd go with {self._title(film)}. It's the most popular of them with viewers."

    def _accept(self, room, slots, text):
        picked = slots.get("picked")
        chosen = None
        if isinstance(picked, int) or (isinstance(picked, str) and picked.isdigit()):
            index = int(picked) - 1
            if 0 <= index < len(room.last_picks):
                chosen = room.last_picks[index]
        if chosen is None:
            norm = key_of(text if not isinstance(picked, str) else picked + " " + text)
            chosen = next((u for u in room.last_picks if key_of(self.rec.films[u].title) in norm), None)
        room.question = ("more", None)
        if chosen:
            if chosen not in room.prefs.liked:
                room.prefs.liked.append(chosen)
            title = self._title(self.rec.films[chosen])
            return random.choice([f"Great choice, enjoy {title}! Let me know if you'd like more movies like it.",
                                  f"{title} it is, enjoy! I can suggest similar movies whenever you like."])
        return random.choice(["Great, enjoy them! If you want more suggestions later, just tell me what you're in "
                              "the mood for.", "Glad I could help. Enjoy the movies!"])

    # ------------------------------------------------------------------ replies

    @staticmethod
    def _plural(reason):
        # "a horror film" -> "horror films" after "they're all"
        reason = re.sub(r"\ba ([\w\- ']+?) film\b", r"\1 films", reason)
        reason = re.sub(r"^(costumes|music) by", r"with \1 by", reason)
        return reason.replace("won or was nominated", "won or were nominated")

    def _genre_name(self, key):
        return re.sub(r" film$", "", key)

    @staticmethod
    def _title(film):
        title = re.sub(r"\s*\((\d{4} )?film\)$", "", film.title)   # "No (2012 film)" -> "No"
        return f"{title} ({film.year})" if film.year else title

    def _recommendation_text(self, room, result, just_explained=False, ask=True):
        p = room.prefs
        lead = ""
        if result.dropped:
            names = {"genre": "genre", "country": "country", "studio": "studio", "period": "time period",
                     "award": "awards"}
            dropped = list(dict.fromkeys(
                (self.rec.label(d[7:]) or "one of the people") if d.startswith("person:") else "the " + names.get(d, d)
                for d in result.dropped))
            lead = f"I couldn't find a movie that matches everything, so I left out {join_and(dropped)}. "
        explained_now = just_explained
        if p.liked and result.shared:
            top = next(((f, v) for f, v, _ in result.shared if self.rec.describe(f, v)), None)
            if not room.explained:
                summary = self.rec.shared_summary(result.shared)
                if summary and len(p.liked) == 1:
                    # one film: no "in common" sentence, the reason per suggestion says what links them
                    lead += f"Here are some movies similar to {self.rec.films[p.liked[0]].title}. "
                elif summary:
                    lead += f"Those movies have something in common: {summary}. "
                    room.explained = explained_now = True
            elif top and not p.people and not any(top[1] in film.attrs[top[0]] for film, _ in result.picks) \
                    and any(top[1] in self.rec.films[u].attrs[top[0]] for u in p.shown - set(room.last_picks)
                            if u in self.rec.films):
                desc = self.rec.describe(*top)
                desc = desc if desc.split()[0] in ("directed", "written", "starring", "part", "from") else "with " + desc
                lead += (f"I've already shown you all the movies {desc} that I know of, "
                         f"so here are some that are similar in other ways. ")
        titles = [self._title(f) for f, _ in result.picks]
        reasons = [why for _, why in result.picks]
        if len(titles) == 1:
            body = f"You might like {titles[0]}" + (f", {reasons[0]}." if reasons[0] else ".")
        elif explained_now and reasons and reasons[0] and all(r == reasons[0] for r in reasons):
            body = random.choice([f"You might like {join_and(titles)}.", f"How about {join_and(titles)}?"])
        elif reasons and all(r == reasons[0] for r in reasons) and reasons[0]:
            reasons = [self._plural(r) for r in reasons]
            body = random.choice([
                f"You might like {join_and(titles)}, all {reasons[0]}.",
                f"How about {join_and(titles)}? They're all {reasons[0]}." if not reasons[0].startswith("with ")
                else f"How about {join_and(titles)}? " + re.sub(
                    r"^with (costumes|music) by (.+)$",
                    lambda m: f"{m.group(2)} {'designed the costumes' if m.group(1) == 'costumes' else 'wrote the music'}"
                              " for all of them.", reasons[0]),
            ])
        elif not all(reasons):
            # a reason for only some of them reads oddly, so just list the titles
            body = random.choice([f"You might like {join_and(titles)}.", f"How about {join_and(titles)}?"])
        else:
            items = [f"{t}, {r}" for t, r in zip(titles, reasons)]
            body = random.choice(["You might like " + "; ".join(items) + ".",
                                  "I'd suggest " + "; ".join(items) + "."])
        tail = random.choice(["", " Have you seen any of these?", " Want more like these, or something different?"])
        if len(titles) == 1:
            tail = random.choice(["", " Have you seen it?", " Want more like this, or something different?"])
        if not ask:
            tail = ""
        return (lead + body + tail).strip()

    def _about_films(self, room, uris):
        # the user names films mid-chat: say which of them fit what they asked for
        p = room.prefs
        uris = list(dict.fromkeys(uris))
        fit = [u for u in uris if self.rec.fits(u, p)]
        rest = [u for u in uris if u not in fit]
        shared = self.rec.shared_attributes(p.liked)
        out = []
        if fit:
            whys = [self.rec.reason(self.rec.films[u], p, shared) for u in fit]
            why = f", {self._plural(whys[0]) if len(fit) > 1 else whys[0]}" \
                if whys[0] and all(w == whys[0] for w in whys) else ""
            titles = join_and(self._title(self.rec.films[u]) for u in fit)
            out.append(f"Good picks! {titles} {'fit' if len(fit) > 1 else 'fits'} what you're looking for{why}.")
            room.last_picks = fit
            p.shown |= set(fit)
        if rest:
            titles = join_and(self._title(self.rec.films[u]) for u in rest)
            out.append(f"{titles} {'are' if len(rest) > 1 else 'is'} less of a match for what you told me so far.")
        room.question = ("more", None)
        out.append("Would you like more suggestions like these?")
        return " ".join(out)

    def _explain(self, room):
        result_reasons = []
        for uri in room.last_picks:
            film = self.rec.films[uri]
            why = self.rec.reason(film, room.prefs, self.rec.shared_attributes(room.prefs.liked))
            if why:
                result_reasons.append(f"{film.title} is {why}" if why.startswith(("a ", "from ", "part "))
                                      else f"{film.title}: {why}")
        if not result_reasons:
            return "I picked them because they match what you told me and many people rated them highly."
        whys = [self.rec.reason(self.rec.films[u], room.prefs, self.rec.shared_attributes(room.prefs.liked))
                for u in room.last_picks]
        if len(whys) > 1 and all(w == whys[0] for w in whys):
            return f"They're all {self._plural(whys[0])}, which is what you asked for."
        return "Here's why: " + "; ".join(result_reasons) + "."
