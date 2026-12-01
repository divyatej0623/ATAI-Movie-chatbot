"""Multi-turn recommendation dialogue: state tracking and dialogue policy.

Per chat room we keep the user's preferences (the slots), what we already showed and the last question we
asked. Each message updates the slots; the policy then either asks one clarifying question or recommends.
"""
import random
import re
import threading
from dataclasses import dataclass, field

from recommender import PEOPLE, Prefs
from slots import LIKE_RX, NO_PREF_RX, SlotReader, decade_of
from qa import SKIP
from textutils import join_and, key_of

N_PICKS = 3
ORDER_OLD = re.compile(r"\b(first|start|starting|earliest|original|oldest)\b", re.I)
ORDER_NEW = re.compile(r"\b(latest|newest|most recent|recent one|last one)\b", re.I)
DIFFERENT = re.compile(r"\b(different|something else|other kind|change it|not (like )?th(ese|ose|at))\b", re.I)
PRESENCE = re.compile(r"^\s*(are you (still )?there|hello\?|anyone there|hey\?|you there)\W*$", re.I)
ACK = re.compile(r"^\s*(ok(ay)?|sounds (good|great)|great|nice|cool|perfect|awesome|thanks?|thank you|"
                 r"will do|alright|i('ll| will| would| d) (watch|try|check out|go with)|i('d| would) like to watch)\b", re.I)
PICK = re.compile(r"\b(which (one|of (them|these|those))|pick (the |one|a )?(best|one)?|best one|the best|"
                  r"help me (pick|choose|decide)|which should i|should i (watch|start with))\b", re.I)
NOT_ACK = re.compile(r"\b(but|more|another|different|else|seen|watched|instead|not|no)\b", re.I)
MOODS = [
    (re.compile(r"\bnostalgi", re.I), {"year_to": 1999}),
    (re.compile(r"\b(cheer (me )?up|feel[- ]good|uplifting|happy|light[- ]hearted|laugh|funny)\b", re.I),
     {"genres": ["comedy"]}),
    (re.compile(r"\b(scary|scare me|creepy|spooky)\b", re.I), {"genres": ["horror"]}),
    (re.compile(r"\b(romantic|date night|love story)\b", re.I), {"genres": ["romance"]}),
    (re.compile(r"\b(suspense|suspenseful|tense|edge of my seat|thrilling)\b", re.I), {"genres": ["thriller"]}),
    (re.compile(r"\b(mind[- ](bending|blowing)|twist)\b", re.I), {"genres": ["science fiction"]}),
    (re.compile(r"\b(cry|tearjerker|emotional|sad)\b", re.I), {"genres": ["drama"]}),
    (re.compile(r"\b(action[- ]packed|adrenaline|explosions)\b", re.I), {"genres": ["action"]}),
    (re.compile(r"\b(with (my )?(kids|children|family)|family night)\b", re.I), {"genres": ["family"]}),
]
ORDINAL = re.compile(r"\b(first|1st|second|2nd|third|3rd|last)( one| movie| film)\b", re.I)
ADD_ON = re.compile(r"\b(more|also|too|as well|but|instead|only|just|accordingly|then)\b", re.I)
TAKE = re.compile(r"\b(watch|go with|take|try|pick|choose|sounds good)\b", re.I)
REC_CUES = re.compile(
    r"\b(recommend\w*|suggest\w*|what (else |other \w+ )?(should|could|can) i watch|something to watch|"
    r"anything to watch|similar (movies|films)|movies? like|films? like|what else|i('m| am) in the mood for|"
    r"looking for (a |an |some )?(\w+ )?(movie|film)s?|give me (a |some )?(\w+ )?(movie|film)s?|"
    r"(movie|film) (night|tonight)|watch tonight)\b", re.I)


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


class Dialogue:
    def __init__(self, recommender, entities, logger, use_llm=True):
        self.rec = recommender
        self.entities = entities
        self.logger = logger
        self.reader = SlotReader(logger, use_llm=use_llm)
        self.rooms = {}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ entry points

    def is_active(self, room_id):
        room = self.rooms.get(room_id)
        return bool(room and room.active)

    def wants(self, text, room_id):
        # is this message part of a recommendation conversation?
        room = self.rooms.get(room_id)
        if room and room.active:
            return True
        if REC_CUES.search(text):
            return True
        films = [e for e in self.entities.recognise(text) if any(u in self.rec.films for u in e["entity_ids"])]
        return bool(films and LIKE_RX.search(text))

    def handle(self, text, room_id):
        with self.lock:
            room = self.rooms.setdefault(room_id, Room())
        if PRESENCE.search(text) and room.active:
            question = room.last_bot if room.last_bot and room.last_bot.rstrip().endswith("?") else None
            reply = "Yes, I'm here! " + (question or "What kind of movie would you like to watch?")
            return reply
        slots = self.reader.read(text, room.last_bot)
        if self.reader.model is None:
            self._rule_slots(text, slots)
        else:
            self._linker_backup(text, slots)
        self.logger.info(f"Slots after checks: {slots}")
        if slots["act"] == "other" and not self._has_content(slots):
            if not room.active:
                return None   # not about recommendations after all
            reply = random.choice(["Would you like more suggestions like these, or should I look for something "
                                   "different?", "Should I find you more movies like these, or try something else?"])
            room.last_bot = reply
            return reply
        room.active = True
        reply = self._step(room, slots, text)
        room.last_bot = reply
        return reply

    # ------------------------------------------------------------------ state tracking

    @staticmethod
    def _has_content(slots):
        return any(slots.get(f) for f in ("liked_films", "disliked_films", "seen_films", "genres", "not_genres",
                                          "people", "not_people", "country", "studio", "year_from", "year_to",
                                          "award", "franchises"))

    def _rule_slots(self, text, slots):
        # no model: films and people from the entity linker, genres and countries from the graph's own words
        slots["act"] = SlotReader.rule_act(text) if slots.get("act") in (None, "other") else slots["act"]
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
        if REC_CUES.search(text) and slots["act"] == "add":
            slots["act"] = "new_request"

    def _linker_backup(self, text, slots):
        # names the model missed or put in the wrong slot, found by the entity linker in the message itself
        named = {key_of(x) for f in ("liked_films", "disliked_films", "seen_films", "people", "not_people")
                 for x in slots.get(f, [])}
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
        words = key_of(text).split()
        franchises = set()
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                chunk = " ".join(words[i:i + n])
                if n == 1 and (chunk in SKIP or len(chunk) < 4):
                    continue
                found = self.rec.resolve_franchise(chunk)
                if found:
                    franchises.add(chunk)
        if franchises:
            slots["franchises"] = sorted(franchises, key=len, reverse=True)[:2]
            # "the avengers movies" means the series; "I liked Avatar" means the one film with that title
            norm = key_of(text)
            as_group = {f for f in franchises if re.search(
                rf"(\b{f}\s+(movies|films|ones|series|franchise|saga)\b|\bwith (the )?{f}\b|\bof (the )?{f}\b(?!\s+and)|"
                rf"\b{f} in it\b)", norm)}
            titles = {key_of(t) for t in slots.get("liked_films", [])}
            slots["franchises"] = [f for f in slots["franchises"] if f in as_group or not self.rec.title_keys.get(key_of(f))
                                   and key_of(f) not in titles]
            slots["liked_films"] = [t for t in slots.get("liked_films", []) if key_of(t) not in as_group]
            for f in ("franchises", "liked_films"):
                if not slots[f]:
                    slots.pop(f)
        for rx, adds in MOODS:
            if rx.search(text):
                for f, v in adds.items():
                    if f == "genres" and not slots.get("genres"):
                        slots["genres"] = list(v)
                    elif f == "year_to" and not re.search(r"\d", text):
                        # no year in the message: the mood decides, not the model's guess
                        slots.pop("year_from", None)
                        slots["year_to"] = v
        if ORDINAL.search(text) and TAKE.search(text):
            pass   # "I'll watch the first one" picks a suggestion, it isn't about release order
        elif ORDER_OLD.search(text):
            slots["order"] = "oldest"
        elif ORDER_NEW.search(text):
            slots["order"] = "newest"
        # a genre slot holding a person's name ("directed by X") is dropped; the person was added above
        slots["genres"] = [g for g in slots.get("genres", []) if self.rec.resolve_genre(g)
                           or self.rec.resolve_country(g)]
        if not slots["genres"]:
            slots.pop("genres")

    def _apply(self, room, slots, text):
        p, rec = room.prefs, self.rec
        act = slots["act"]
        has_new = self._has_content(slots)
        wants_other = room.question and room.question[0] == "different" and has_new
        answering = room.question and room.question[0] in ("person", "period", "genre", "studio")
        # a new request, or a new set of liked films, starts a new search
        new_liked = [t for t in slots.get("liked_films", []) if rec.resolve_title(t) not in p.liked + list(p.shown)]
        fresh = not answering and has_new and ((REC_CUES.search(text) and not ADD_ON.search(text)) or len(new_liked) >= 2)
        if act == "restart" or wants_other or fresh:
            # a fresh set of preferences replaces the old one; what was seen or shown stays excluded
            room.prefs = p = Prefs(disliked=p.disliked, seen=p.seen, shown=p.shown)
            room.asked, room.explained = set(), False
            room.last_picks = []   # earlier suggestions belong to the old request
        change = act == "change"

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
            p.genres = genres if change else p.genres | genres
        not_genres = {rec.resolve_genre(g) for g in slots.get("not_genres", [])} - {None}
        p.not_genres |= not_genres
        p.genres -= not_genres
        people = {rec.resolve_person(x) for x in slots.get("people", [])} - {None}
        if people:
            p.people = people if change else p.people | people
        not_people = {rec.resolve_person(x) for x in slots.get("not_people", [])} - {None}
        p.not_people |= not_people
        p.people -= not_people
        if slots.get("country"):
            countries = rec.resolve_country(slots["country"])
            if countries:
                p.countries = countries
        if slots.get("studio"):
            studios = rec.resolve_studio(slots["studio"])
            if studios:
                p.studios = studios
        if "year_from" in slots or "year_to" in slots:
            p.year_from, p.year_to = slots.get("year_from"), slots.get("year_to")
        if slots.get("award") is True:
            p.award = True
        franchises = set().union(*(rec.resolve_franchise(f) for f in slots.get("franchises", []))) \
            if slots.get("franchises") else set()
        if franchises:
            p.franchises = franchises
        if slots.get("order"):
            p.order = slots["order"]

        # answers to our own last question
        if room.question and act in ("affirm", "add") and not has_new:
            kind, value = room.question
            if kind == "person":
                p.people = {value}
            elif kind == "studio":
                p.studios = value
        if act == "seen_all":
            p.seen |= set(room.last_picks)
        if room.question and room.question[0] == "period" and not (p.year_from or p.year_to) \
                and not NO_PREF_RX.search(text):
            decade = decade_of(text)
            if decade:
                p.year_from, p.year_to = decade

    # ------------------------------------------------------------------ dialogue policy

    def _step(self, room, slots, text):
        act = slots["act"]
        if act == "why" and room.last_picks:
            return self._explain(room)
        reply = self._chat_reply(room, slots, text)
        if reply:
            return reply
        asked_before = room.question
        before = (set(room.prefs.genres), set(room.prefs.people), set(room.prefs.countries),
                  room.prefs.year_from, room.prefs.year_to)
        self._apply(room, slots, text)
        narrowed = before != (set(room.prefs.genres), set(room.prefs.people), set(room.prefs.countries),
                              room.prefs.year_from, room.prefs.year_to)
        # the user turned down or narrowed the last suggestions: keep the ones that still fit
        if room.last_picks and act not in ("restart", "more") and not REC_CUES.search(text):
            rejected = any(u in room.prefs.seen | room.prefs.disliked for u in room.last_picks)
            if rejected or narrowed:
                left = [u for u in room.last_picks if self.rec.fits(u, room.prefs)]
                if 0 < len(left) < len(room.last_picks):
                    room.last_picks = left
                    room.question = None
                    titles = join_and(self._title(self.rec.films[u]) for u in left)
                    return random.choice([f"Then I'd go with {titles}.", f"In that case, {titles} should suit you."])
        room.question = None
        p = room.prefs
        notes = []
        if slots.get("max_minutes"):
            notes.append("I don't have running times in my data, so I can't filter by length.")
        if room.missing:
            notes.append(f"I couldn't find {join_and(room.missing)} in my movie data.")
            room.missing = []

        if room.last_picks and not self._has_content(slots) and DIFFERENT.search(text):
            room.question = ("different", None)
            return random.choice([
                "No problem! What should be different: the genre, the time period, or can you name a movie you "
                "enjoyed?",
                "Sure. What would you like instead, another genre, another decade, or something like a movie you "
                "love?"])
        ordinal = ORDINAL.search(text)
        if ordinal and room.last_picks and TAKE.search(text):
            index = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}[ordinal.group(1).lower()]
            if -len(room.last_picks) <= index < len(room.last_picks):
                chosen = room.last_picks[index]
                p.order = None
                if chosen not in p.liked:
                    p.liked.append(chosen)
        taken = [u for u in p.liked if u in room.last_picks]
        if taken and TAKE.search(text) and not any(slots.get(f) for f in ("genres", "people", "franchises")):
            title = self._title(self.rec.films[taken[-1]])
            room.question = ("more", None)
            return random.choice([f"Great choice, enjoy {title}! Let me know if you'd like more movies like it.",
                                  f"{title} it is, enjoy! I can suggest similar movies whenever you like."])

        if act == "seen_all" and room.last_picks:
            person = self.rec.frequent_person(room.last_picks, p)
            if person and ("person", person) not in room.asked:
                room.asked.add(("person", person))
                room.question = ("person", person)
                name = self.rec.label(person)
                return random.choice([
                    f"Got it! {name} is in most of those. Do you like {name}?",
                    f"Fair enough. Many of those star {name}. Would you like more films with {name}?",
                ])

        if p.empty():
            room.question = ("genre", None)
            room.asked.add("genre")
            return random.choice([
                "Happy to help! What kind of movie are you in the mood for, for example a comedy, a thriller or an "
                "animated film? You can also name a few movies you liked.",
                "Sure! Tell me a genre you enjoy, or a couple of movies you liked, and I'll find something similar.",
            ])

        # only a broad genre so far: one question narrows it down a lot
        broad = p.genres and not (p.liked or p.people or p.countries or p.studios or p.year_from or p.year_to)
        if broad and "period" not in room.asked and act not in ("no_preference", "deny", "more") \
                and not (asked_before and act in ("affirm", "deny", "no_preference")):
            room.asked.add("period")
            room.question = ("period", None)
            genre = join_and(sorted(self._genre_name(g) for g in p.genres))
            return random.choice([
                f"Sure, {genre} it is! Do you prefer newer movies (after 2000) or older ones (before 2000)?",
                f"Good choice. Are you in the mood for a recent {genre} movie, or an older classic?",
            ])

        result = self.rec.recommend(p, n=N_PICKS)
        if not result.picks:
            return " ".join(notes + ["Sorry, I couldn't find any movie that fits. Could you tell me a bit more, "
                                     "for example a genre or a movie you liked?"])
        room.last_picks = [film.uri for film, _ in result.picks]
        p.shown |= set(room.last_picks)
        return " ".join(notes + [self._recommendation_text(room, result)])

    def _chat_reply(self, room, slots, text):
        # not every message asks for new films: thanks, picking one of the suggestions, choosing one to watch
        if not room.last_picks:
            return None
        norm = key_of(text)
        named = [u for u in room.last_picks if key_of(self.rec.films[u].title) in norm]
        new_info = any(slots.get(f) for f in ("genres", "not_genres", "people", "not_people", "franchises", "country",
                                                "studio", "year_from", "year_to", "award"))
        if PICK.search(text) and not new_info:
            options = named or room.last_picks
            best = max(options, key=lambda u: self.rec.popularity(self.rec.films[u]))
            film = self.rec.films[best]
            why = self.rec.reason(film, room.prefs, self.rec.shared_attributes(room.prefs.liked))
            room.question = ("more", None)
            if why and why != "popular and highly rated":
                return (f"If I had to pick one, I'd go with {self._title(film)} ({why}). It's also the most popular "
                        f"of them with viewers.")
            return f"If I had to pick one, I'd go with {self._title(film)}. It's the most popular of them with viewers."
        plain_ack = ((ACK.search(text) or TAKE.search(text)) and not NOT_ACK.search(text) and not new_info
                     and not REC_CUES.search(text) and not slots.get("liked_films"))
        picked_one = bool(named) and bool(TAKE.search(text) or ACK.search(text)) and not new_info
        accepting = plain_ack or picked_one
        if accepting:
            room.question = ("more", None)
            if named:
                chosen = named[0]
                if chosen not in room.prefs.liked:
                    room.prefs.liked.append(chosen)
                return random.choice([f"Great choice, enjoy {self._title(self.rec.films[chosen])}! Let me know if "
                                      f"you'd like more movies like it.",
                                      f"{self._title(self.rec.films[chosen])} it is, enjoy! I can suggest similar "
                                      f"movies whenever you like."])
            return random.choice(["Great, enjoy them! If you want more suggestions later, just tell me what you're in "
                                  "the mood for.", "Glad I could help. Enjoy the movies!"])
        return None

    # ------------------------------------------------------------------ replies

    @staticmethod
    def _plural(reason):
        # "a horror film" -> "horror films" after "they're all"
        reason = re.sub(r"\ba ([\w\- ']+?) film\b", r"\1 films", reason)
        return reason.replace("won or was nominated", "won or were nominated")

    def _genre_name(self, key):
        return re.sub(r" film$", "", key)

    @staticmethod
    def _title(film):
        return f"{film.title} ({film.year})" if film.year else film.title

    def _recommendation_text(self, room, result):
        p = room.prefs
        lead = ""
        if result.dropped:
            names = {"genre": "genre", "country": "country", "studio": "studio", "period": "time period",
                     "award": "awards"}
            dropped = [names.get(d, "person" if d.startswith("person:") else d) for d in result.dropped]
            lead = (f"I couldn't find a movie that matches everything, so I left out the {join_and(dropped)}. ")
        explained_now = False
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
            elif top and not any(top[1] in film.attrs[top[0]] for film, _ in result.picks):
                desc = self.rec.describe(*top)
                desc = desc if desc.split()[0] in ("directed", "written", "starring", "part", "from") else "with " + desc
                lead += (f"I've already shown you all the movies {desc} that I know of, "
                         f"so here are some that are similar in other ways. ")
        titles = [self._title(f) for f, _ in result.picks]
        reasons = [why for _, why in result.picks]
        if explained_now and reasons and reasons[0] and all(r == reasons[0] for r in reasons):
            body = random.choice([f"You might like {join_and(titles)}.", f"How about {join_and(titles)}?"])
        elif reasons and all(r == reasons[0] for r in reasons) and reasons[0]:
            reasons = [self._plural(r) for r in reasons]
            body = random.choice([
                f"You might like {join_and(titles)}, all {reasons[0]}.",
                f"How about {join_and(titles)}? They're all {reasons[0]}.",
            ])
        else:
            items = [f"{t}, {r}" if r else t for t, r in zip(titles, reasons)]
            body = random.choice(["You might like " + "; ".join(items) + ".",
                                  "I'd suggest " + "; ".join(items) + "."])
        tail = random.choice(["", " Have you seen any of these?", " Want more like these, or something different?"])
        return (lead + body + tail).strip()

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
        return "Here's why: " + "; ".join(result_reasons) + "."
