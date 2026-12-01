"""Reads the user's preferences out of one chat message (slot filling).

The LLM proposes slots as JSON; the code then checks every name against the graph, so only films, people,
genres and countries that exist end up in the dialogue state. Without the LLM, a smaller rule-based reader
takes over.
"""
import json
import os
import re
import time

from textutils import normalize

MLX_MODELS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "qwen2.5-3b-4bit"),
              "mlx-community/Qwen2.5-3B-Instruct-4bit"]

ACTS = {"new_request", "add", "change", "restart", "affirm", "deny", "no_preference", "seen_all", "more", "why",
        "other"}

SYSTEM = """You track a user's movie preferences in a recommendation chat.
Read the bot's previous message and the user's new message. Output ONLY one compact JSON object with the
fields that the NEW message sets. Leave out every field it does not mention.

Fields:
- act: one of new_request, add, change, restart, affirm, deny, no_preference, seen_all, more, why, other
  (new_request = asks for recommendations; add = adds a preference; change = replaces an earlier preference;
  restart = wants to start over; affirm/deny = yes/no to the bot's question; no_preference = does not mind or
  lets the bot choose; seen_all = has seen all suggested films; more = wants more suggestions;
  why = asks why a film was suggested; other = not about recommendations)
- liked_films, disliked_films, seen_films: lists of titles exactly as the user wrote them
- genres, not_genres: lists of genres
- people, not_people: lists of names (actors, directors, crew)
- country: a country name
- studio: a production company
- year_from, year_to: numbers (a decade like the 80s is 1980 to 1989)
- max_minutes: a number
- award: true if the user wants award-winning films

Examples:
Bot: (none)
User: Can you suggest a western with Clint Eastwood?
{"act":"new_request","genres":["western"],"people":["Clint Eastwood"]}

Bot: Do you prefer older or newer films?
User: newer, from after 2010
{"act":"add","year_from":2011}

Bot: You might like Heat, Collateral and Thief.
User: I saw Heat already, and I don't want anything with Tom Cruise
{"act":"add","seen_films":["Heat"],"not_people":["Tom Cruise"]}

Bot: Do you like Meryl Streep?
User: sure
{"act":"affirm"}

Bot: (none)
User: I loved Amelie and hated Taxi Driver, any ideas?
{"act":"new_request","liked_films":["Amelie"],"disliked_films":["Taxi Driver"]}"""

NAME_FIELDS = ("liked_films", "disliked_films", "seen_films", "people", "not_people")
LIST_FIELDS = NAME_FIELDS + ("genres", "not_genres")
FIELD_ALIASES = {"genre": "genres", "not_genre": "not_genres", "excluded_genres": "not_genres",
                 "person": "people", "actor": "people", "actors": "people", "director": "people",
                 "directors": "people", "not_person": "not_people", "excluded_people": "not_people",
                 "movies": "liked_films", "films": "liked_films", "liked_movies": "liked_films",
                 "disliked_movies": "disliked_films", "not_liked_films": "disliked_films",
                 "seen_movies": "seen_films", "watched_films": "seen_films", "countries": "country",
                 "production_company": "studio"}

NEGATION_RX = re.compile(r"\b(no|not|without|except|avoid|hate|hated|dislike|disliked|didn ?t|don ?t|do not|did not|"
                         r"never|nothing with|anything but|isn ?t|wasn ?t)\b", re.I)
NO_PREF_RX = re.compile(r"\b(you (choose|pick|decide)|i don ?t (know|mind|care)|i do not (mind|care)|"
                        r"doesn ?t matter|does not matter|whatever|surprise me|anything is fine|no preference)\b", re.I)
OLDER_RX = re.compile(r"\b(older|old ones|classics?|before 2000)\b", re.I)
NEWER_RX = re.compile(r"\b(newer|new ones|recent|modern|after 2000)\b", re.I)
DECADE_RX = re.compile(r"\b(?:(19|20)?(\d)0s|(nineteen|twenty)?\s*(twenties|thirties|forties|fifties|sixties|seventies|"
                       r"eighties|nineties))\b", re.I)
WORD_DECADES = {"twenties": 2, "thirties": 3, "forties": 4, "fifties": 5, "sixties": 6, "seventies": 7,
                "eighties": 8, "nineties": 9}
YES_RX = re.compile(r"^\s*(yes|yeah|yep|sure|ok|okay|of course|definitely|absolutely|i do|sounds good|love (him|her|them))\b", re.I)
NO_RX = re.compile(r"^\s*(no|nope|not really|nah|i don ?t)\b", re.I)
SEEN_ALL_RX = re.compile(r"\b(seen|watched|saw) (them all|all of them|all those|those all|every one)\b", re.I)
MORE_RX = re.compile(r"\b(more|another|other (ones|options|suggestions)|anything else|what else)\b", re.I)
WHY_RX = re.compile(r"^\s*why\b", re.I)
RESTART_RX = re.compile(r"\b(start (over|again)|new search|forget (that|everything|all that)|reset)\b", re.I)
LIKE_RX = re.compile(r"\b(like|liked|love|loved|enjoy|enjoyed|adore|favou?rite|similar to)\b", re.I)
DISLIKE_RX = re.compile(r"\b(didn ?t|did not|don ?t|do not) (like|enjoy|love)|\b(hated|hate|disliked)\b", re.I)


GENRE_WORDS = {"animated": ("cartoon", "animat", "anime"), "science fiction": ("sci", "science"),
               "romance": ("roman", "love stor"), "children s": ("kid", "child", "family"),
               "comedy": ("comed", "funny", "comic"), "horror": ("horror", "scary"), "documentary": ("documentar",)}


def genre_mentioned(genre, text):
    # the model sometimes adds a genre nobody asked for; keep it only if the message hints at it
    key = re.sub(r"\s+(movies?|films?)$", "", normalize(genre))
    if not key:
        return False
    stems = GENRE_WORDS.get(key, ()) + (key[:5],)
    return any(s in text for s in stems)


STUDIO_RX = re.compile(r"\b(disney|pixar|marvel|dreamworks|ghibli|warner bros|warner|paramount|universal|lionsgate|"
                       r"a24|miramax|lucasfilm|columbia|metro goldwyn mayer|mgm|20th century fox|illumination|"
                       r"blumhouse|aardman|laika)\b", re.I)


def decade_of(text):
    m = DECADE_RX.search(text)
    if not m:
        return None
    if m.group(2):
        century = m.group(1) or ("20" if m.group(2) in "012" else "19")
        start = int(century + m.group(2) + "0")
    else:
        start = (2000 if (m.group(3) or "").lower() == "twenty" else 1900) + 10 * WORD_DECADES[m.group(4).lower()]
    return start, start + 9


class SlotReader:
    def __init__(self, logger, use_llm=True):
        self.logger = logger
        self.model = self.tokenizer = None
        if use_llm:
            self._load()

    def _load(self):
        try:
            from mlx_lm import load
            from mlx_lm.sample_utils import make_sampler
        except ImportError:
            self.logger.warning("mlx-lm not available, reading preferences with rules only")
            return
        for name in MLX_MODELS:
            if name.startswith("/") and not os.path.isdir(name):
                continue
            try:
                start = time.time()
                self.model, self.tokenizer = load(name)
                self.sampler = make_sampler(temp=0.0)
                self._cache_prefix()
                self._llm("hi", None)   # the first call is slow, so make it before any user is waiting
                self.logger.info(f"Slot model {name} loaded in {time.time() - start:.1f}s")
                return
            except Exception as exc:
                self.logger.warning(f"Could not load slot model {name}: {exc}")

    def read(self, message, bot_said=None):
        out = self._llm(message, bot_said) if self.model is not None else None
        if out is None:
            out = {}
        self._fix(out, message, bot_said)
        return out

    def _cache_prefix(self):
        # the instructions are the same for every message: run them once and keep their key/value cache
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        prefix = self.tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}], tokenize=False)
        self.prefix_tokens = self.tokenizer.encode(prefix)
        self.cache = make_prompt_cache(self.model)
        self.model(mx.array(self.prefix_tokens)[None], cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.prefix_len = self.cache[0].offset

    def _llm(self, message, bot_said):
        from mlx_lm import generate
        from mlx_lm.models.cache import trim_prompt_cache
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Bot: {(bot_said or '(none)')[:400]}\nUser: {message}"}]
        tokens = self.tokenizer.encode(
            self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        start = time.time()
        if tokens[:len(self.prefix_tokens)] == self.prefix_tokens:
            try:
                raw = generate(self.model, self.tokenizer, prompt=tokens[len(self.prefix_tokens):],
                               max_tokens=120, sampler=self.sampler, prompt_cache=self.cache)
            finally:
                trim_prompt_cache(self.cache, self.cache[0].offset - self.prefix_len)
        else:
            raw = generate(self.model, self.tokenizer, prompt=tokens, max_tokens=120, sampler=self.sampler)
        self.logger.info(f"Slots ({time.time() - start:.2f}s): {raw.strip()}")
        try:
            out = json.loads(raw.strip().strip("`").removeprefix("json").strip())
            return out if isinstance(out, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _fix(out, message, bot_said):
        # the model sometimes uses its own field names or a single value instead of a list
        for alias, target in FIELD_ALIASES.items():
            if alias in out:
                value = out.pop(alias)
                if target in LIST_FIELDS:
                    value = value if isinstance(value, list) else [value]
                    out[target] = list(out.get(target) or []) + value
                elif target not in out:
                    out[target] = value
        if isinstance(out.get("year"), (int, str)) and str(out["year"]).isdigit():
            year = int(out.pop("year"))
            out.setdefault("year_from", year)
            out.setdefault("year_to", year)
        for f in LIST_FIELDS:
            if isinstance(out.get(f), str):
                out[f] = [out[f]]
        # names only count when the user actually wrote them (the bot's own message is no source)
        text = normalize(message)
        words = set(text.split())
        for f in LIST_FIELDS:
            values = out.get(f)
            if not isinstance(values, list):
                out.pop(f, None)
                continue
            kept = [str(v) for v in values if normalize(v) and (normalize(v) in text
                                                                or (f in NAME_FIELDS and normalize(v).split()[-1] in words)
                                                                or (f in ("genres", "not_genres") and genre_mentioned(v, text)))]
            if kept:
                out[f] = kept
            else:
                out.pop(f)
        if out.get("act") not in ACTS:
            out["act"] = "other"
        # exclusions and dislikes need a negation in the user's own words; otherwise the name is a plain preference
        if not NEGATION_RX.search(message):
            if out.get("not_people"):
                out["people"] = list(out.get("people") or []) + out.pop("not_people")
            out.pop("not_genres", None)
            if out.get("disliked_films") and not out.get("liked_films") and LIKE_RX.search(message):
                out["liked_films"] = out.pop("disliked_films")
            out.pop("disliked_films", None)
        # small, well-known phrasings the model gets wrong now and then
        if NO_PREF_RX.search(message) and out["act"] in ("add", "other", "affirm"):
            out["act"] = "no_preference"
        # acts the model copies from the bot's own question ("Want more like these?") need the user's words too
        if out["act"] == "more" and not MORE_RX.search(message):
            out["act"] = "add"
        if out["act"] == "why" and not re.search(r"\bwhy\b", message, re.I):
            out["act"] = "add"
        if RESTART_RX.search(message):
            out["act"] = "restart"
        if SEEN_ALL_RX.search(message):
            out["act"] = "seen_all"
        asked_period = bot_said and re.search(r"\b(older|newer|decade|period|era)\b", bot_said, re.I)
        if asked_period and OLDER_RX.search(message) and not NEWER_RX.search(message):
            out.pop("year_from", None)
            out["year_to"] = 1999
        elif asked_period and NEWER_RX.search(message) and not OLDER_RX.search(message):
            out.pop("year_to", None)
            out["year_from"] = 2000
        decade = decade_of(message)
        if decade:
            out["year_from"], out["year_to"] = decade
        for f in ("year_from", "year_to", "max_minutes"):
            if f in out:
                try:
                    out[f] = int(out[f])
                except (TypeError, ValueError):
                    out.pop(f)
        # the model sometimes fills fields with empty placeholders; a year must also appear in the message
        for f in list(out):
            if f != "act" and out[f] in ("", None, 0, False, [], {}):
                out.pop(f)
        if "max_minutes" in out and not (re.search(r"\b\d{2,3}\s*(min|mins|minutes|hours?|h)\b", message, re.I)
                                         and isinstance(out["max_minutes"], int) and out["max_minutes"] > 0):
            out.pop("max_minutes")
        studio = STUDIO_RX.search(message)
        if studio and not out.get("studio"):
            out["studio"] = studio.group(1)
        years = [int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", message)]
        for f in ("year_from", "year_to"):
            period_words = asked_period and (OLDER_RX.search(message) or NEWER_RX.search(message))
            if f in out and not (decade or period_words or any(abs(out[f] - y) <= 1 for y in years)):
                out.pop(f)
        if not isinstance(out.get("country", ""), str) or not isinstance(out.get("studio", ""), str):
            out.pop("country", None)
            out.pop("studio", None)

    @staticmethod
    def rule_act(message):
        # used when there's no model: a rough guess at what the message does
        if RESTART_RX.search(message):
            return "restart"
        if SEEN_ALL_RX.search(message):
            return "seen_all"
        if WHY_RX.search(message):
            return "why"
        if NO_PREF_RX.search(message):
            return "no_preference"
        if YES_RX.search(message):
            return "affirm"
        if NO_RX.search(message):
            return "deny"
        if MORE_RX.search(message):
            return "more"
        return "add"
