"""Understands one chat message in a recommendation conversation (dialogue act + slot filling).

The LLM reads the bot's last message and the user's new one and returns JSON: what kind of message it is (the
act) and which preferences it sets (the slots). The code then checks the result against the message and the graph,
so only names the user really wrote, and that exist, end up in the dialogue state. Without the LLM a small
rule-based reader takes over.
"""
import json
import os
import re
import time

from textutils import normalize

MLX_MODELS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "qwen2.5-7b-4bit"),
              "mlx-community/Qwen2.5-7B-Instruct-4bit",
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "qwen2.5-3b-4bit"),
              "mlx-community/Qwen2.5-3B-Instruct-4bit"]
if os.environ.get("ATAI_SLOT_MODEL"):
    MLX_MODELS.insert(0, os.environ["ATAI_SLOT_MODEL"])

ACTS = {"recommend", "refine", "answer", "accept", "pick_for_me", "more", "different", "why", "seen_all",
        "thanks", "restart", "presence", "question", "other"}

SYSTEM = """You understand one user message in a movie recommendation chat.
Read the bot's previous message and the user's new message. Output ONLY one compact JSON object. Always give
"act"; give other fields only when the NEW message sets them.

act, one of:
- recommend: wants movie suggestions, or tells which movies or kinds of movies they like (a new search)
- refine: adds or changes a preference for the current suggestions (genre, period, person, country...)
- answer: answers the bot's question (also "yes", "no", "I don't mind", "you choose")
- accept: decides to watch one or more of the suggested movies
- pick_for_me: asks the bot to choose one of the suggested movies
- more: wants more suggestions like the last ones
- different: wants something different from the last suggestions, without saying what
- why: asks why the bot suggested something
- seen_all: has already seen all suggested movies (also when they then ask for something different)
- thanks: thanks the bot or ends the chat, without asking for anything
- restart: wants to start over
- presence: checks if the bot is there
- question: asks a factual question about a movie or person
- other: anything else
Only write the fields that the user's message sets; leave out everything else.

Fields:
- liked_films, disliked_films, seen_films: titles exactly as the user wrote them
- genres, not_genres: genres (a mood counts too: cheer me up = comedy, scary = horror, date night = romance)
- people, not_people: names of actors, directors or other crew
- country, studio: one name each
- year_from, year_to: numbers (the 80s = 1980 to 1989, older = up to 1999, newer = from 2000)
- order: "oldest" or "newest" when the user wants the first or the latest ones
- picked: the title, or the position 1, 2 or 3, of a suggested movie the user chose
- choice: 1 or 2 when the user picks one of two options the bot offered
- yes: true or false for a yes/no answer
- max_minutes: a number
- award: true if the user wants award-winning movies

Examples:
Bot: (none)
User: I watched Heat and Collateral recently, both were great
{"act":"recommend","liked_films":["Heat","Collateral"]}

Bot: (none)
User: something funny with Jim Carrey from the 90s?
{"act":"recommend","genres":["comedy"],"people":["Jim Carrey"],"year_from":1990,"year_to":1999}

Bot: Do you prefer newer movies or older ones?
User: older ones
{"act":"answer","year_to":1999}

Bot: Both are Michael Mann crime films. More of Michael Mann's work, or crime films in general?
User: his work
{"act":"answer","choice":1}

Bot: You might like Thief, Miami Vice and The Insider.
User: I saw Thief already, and nothing with Tom Cruise please
{"act":"refine","seen_films":["Thief"],"not_people":["Tom Cruise"]}

Bot: You might like Thief, Miami Vice and The Insider.
User: I watched The Insider but I didn't like it
{"act":"refine","seen_films":["The Insider"],"disliked_films":["The Insider"]}

Bot: You might like Thief, Miami Vice and The Insider.
User: let's start over, I want a Spanish horror movie from the 2000s
{"act":"restart","genres":["horror"],"country":"Spain","year_from":2000,"year_to":2009}

Bot: (none)
User: show me the earliest Batman movies
{"act":"recommend","order":"oldest"}

Bot: You might like Thief, Miami Vice and The Insider.
User: ok I'll go with the second one
{"act":"accept","picked":2}

Bot: You might like Thief, Miami Vice and The Insider.
User: which of those would you watch first?
{"act":"pick_for_me"}

Bot: Do you like Meryl Streep?
User: sure, she is great
{"act":"answer","yes":true}

Bot: You might like Thief, Miami Vice and The Insider.
User: nah, something else
{"act":"different"}

Bot: You might like Thief, Miami Vice and The Insider.
User: I've already seen all of them. Can you recommend something different?
{"act":"seen_all"}

Bot: You might like Thief, Miami Vice and The Insider.
User: I'd like movies by Wes Anderson. Can you recommend some?
{"act":"recommend","people":["Wes Anderson"]}"""

NAME_FIELDS = ("liked_films", "disliked_films", "seen_films", "people", "not_people")
LIST_FIELDS = NAME_FIELDS + ("genres", "not_genres")
FIELD_ALIASES = {"genre": "genres", "not_genre": "not_genres", "excluded_genres": "not_genres",
                 "person": "people", "actor": "people", "actors": "people", "director": "people",
                 "directors": "people", "not_person": "not_people", "excluded_people": "not_people",
                 "movies": "liked_films", "films": "liked_films", "liked_movies": "liked_films",
                 "disliked_movies": "disliked_films", "not_liked_films": "disliked_films",
                 "seen_movies": "seen_films", "watched_films": "seen_films", "countries": "country",
                 "production_company": "studio"}

# checks on the model's output, not on phrasings
NEGATION_RX = re.compile(r"\b(no|not|without|except|avoid|hate|hated|dislike|disliked|didn ?t|don ?t|do not|did not|"
                         r"never|nothing with|anything but|isn ?t|wasn ?t|nor)\b", re.I)
RUNTIME_RX = re.compile(r"\b\d{2,3}\s*(min|mins|minutes|hours?|h)\b", re.I)
DECADE_RX = re.compile(r"\b(?:(19|20)?(\d)0s|(nineteen|twenty)?\s*(twenties|thirties|forties|fifties|sixties|seventies|"
                       r"eighties|nineties))\b", re.I)
WORD_DECADES = {"twenties": 2, "thirties": 3, "forties": 4, "fifties": 5, "sixties": 6, "seventies": 7,
                "eighties": 8, "nineties": 9}
LIKE_RX = re.compile(r"\b(like|liked|love|loved|enjoy|enjoyed|adore|favou?rite|fan of|similar to)\b", re.I)

# the graph's own vocabulary: words people use for genres and well-known studios
GENRE_WORDS = {"animated": ("cartoon", "animat", "anime", "pixar", "disney"), "science fiction": ("sci", "science"),
               "romance": ("roman", "love stor", "date"), "children s": ("kid", "child", "family"),
               "comedy": ("comed", "funny", "comic", "laugh", "cheer", "feel good", "feel-good", "light"),
               "horror": ("horror", "scary", "scare", "creepy", "spooky"), "documentary": ("documentar",),
               "thriller": ("thrill", "suspense", "tense"), "drama": ("drama", "cry", "emotional", "sad")}
STUDIO_RX = re.compile(r"\b(disney|pixar|marvel|dreamworks|ghibli|warner bros|warner|paramount|universal|lionsgate|"
                       r"a24|miramax|lucasfilm|columbia|metro goldwyn mayer|mgm|20th century fox|illumination|"
                       r"blumhouse|aardman|laika)\b", re.I)


def genre_mentioned(genre, text):
    # the model sometimes adds a genre nobody asked for; keep it only if the message hints at it
    key = re.sub(r"\s+(movies?|films?)$", "", normalize(genre))
    if not key:
        return False
    stems = GENRE_WORDS.get(key, ()) + (key[:5],)
    return any(s in text for s in stems)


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
        self.name = None
        self.text_caches = {}   # system prompt -> (tokens, key/value cache, length) for complete()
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
                self.name = name
                self.logger.info(f"Slot model {name} loaded in {time.time() - start:.1f}s")
                return
            except Exception as exc:
                self.model = None
                self.logger.warning(f"Could not load slot model {name}: {exc}")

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

    def read(self, message, bot_said=None):
        out = self._llm(message, bot_said) if self.model is not None else None
        if out is None:
            out = {"act": self.rule_act(message, bot_said)}
        self._fix(out, message, bot_said)
        return out

    def _llm(self, message, bot_said):
        from mlx_lm.models.cache import trim_prompt_cache
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Bot: {(bot_said or '(none)')[:400]}\nUser: {message}"}]
        tokens = self.tokenizer.encode(
            self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
        start = time.time()
        if tokens[:len(self.prefix_tokens)] == self.prefix_tokens:
            try:
                raw = self._generate(tokens[len(self.prefix_tokens):], prompt_cache=self.cache)
            finally:
                trim_prompt_cache(self.cache, self.cache[0].offset - self.prefix_len)
        else:
            raw = self._generate(tokens)
        self.logger.info(f"Slots ({time.time() - start:.2f}s): {raw.strip()}")
        try:
            out = json.loads(raw.strip().strip("`").removeprefix("json").strip())
            return out if isinstance(out, dict) else None
        except json.JSONDecodeError:
            return None

    def complete(self, system, user, max_tokens=160):
        # free text from the same model (used for RAG answers); the slot prompt cache is not touched
        if self.model is None:
            return None
        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        start = time.time()
        if system not in self.text_caches:
            # the fixed instructions are run once and their key/value cache is kept, as for the slot prompt
            prefix = self.tokenizer.encode(self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}], tokenize=False))
            cache = make_prompt_cache(self.model)
            self.model(mx.array(prefix)[None], cache=cache)
            mx.eval([c.state for c in cache])
            self.text_caches[system] = (prefix, cache, cache[0].offset)
        prefix, cache, prefix_len = self.text_caches[system]
        tokens = self.tokenizer.encode(self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=False))
        try:
            if tokens[:len(prefix)] == prefix:
                out = generate(self.model, self.tokenizer, prompt=tokens[len(prefix):], max_tokens=max_tokens,
                               sampler=self.sampler, prompt_cache=cache)
            else:
                out = generate(self.model, self.tokenizer, prompt=tokens, max_tokens=max_tokens, sampler=self.sampler)
        finally:
            trim_prompt_cache(cache, cache[0].offset - prefix_len)
        self.logger.info(f"LLM text ({time.time() - start:.2f}s)")
        return out.strip()

    def _generate(self, prompt, **kwargs):
        # stop as soon as the JSON object is closed, instead of letting the model list every empty field
        from mlx_lm import stream_generate
        text, depth, in_string, escaped = "", 0, False, False
        for response in stream_generate(self.model, self.tokenizer, prompt=prompt, max_tokens=100,
                                        sampler=self.sampler, **kwargs):
            for ch in response.text:
                text += ch
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                elif ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text
        return text

    @staticmethod
    def _fix(out, message, bot_said):
        # field names and value shapes the model sometimes gets creative with
        for alias, target in FIELD_ALIASES.items():
            if alias in out:
                value = out.pop(alias)
                if target in LIST_FIELDS:
                    value = value if isinstance(value, list) else [value]
                    out[target] = list(out.get(target) or []) + value
                elif target not in out:
                    out[target] = value
        for f in LIST_FIELDS:
            if isinstance(out.get(f), str):
                out[f] = [out[f]]
        if out.get("act") not in ACTS:
            out["act"] = "other"
        if out["act"] == "accept" and message.rstrip().endswith("?"):
            out["act"] = "pick_for_me"   # a question about the suggestions asks us to choose
        text = normalize(message)
        words = set(text.split())

        # names only count when the user actually wrote them (the bot's own message is no source)
        for f in LIST_FIELDS:
            values = out.get(f)
            if not isinstance(values, list):
                out.pop(f, None)
                continue
            kept = [str(v) for v in values if normalize(v) and (
                normalize(v) in text
                or (f in NAME_FIELDS and normalize(v).split()[-1] in words)
                or (f in ("genres", "not_genres") and genre_mentioned(v, text)))]
            if kept:
                out[f] = kept
            else:
                out.pop(f)
        # an exclusion or a dislike needs a negation in the user's own words
        if not NEGATION_RX.search(message):
            if out.get("not_people"):
                out["people"] = list(out.get("people") or []) + out.pop("not_people")
            out.pop("not_genres", None)
            if out.get("disliked_films") and LIKE_RX.search(message):
                out["liked_films"] = list(out.get("liked_films") or []) + out.pop("disliked_films")
            out.pop("disliked_films", None)
        # numbers: a running time needs minutes or hours in the message; years need a year, a decade, or an
        # answer to the bot's own question about the period
        if "max_minutes" in out and not RUNTIME_RX.search(message):
            out.pop("max_minutes")
        decade = decade_of(message)
        if decade:
            out["year_from"], out["year_to"] = decade
        asked_period = bot_said and re.search(r"\b(older|newer|recent|decade|period|era|classic)\b", bot_said, re.I)
        years = [int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", message)]
        for f in ("year_from", "year_to", "max_minutes", "choice"):
            if f in out:
                try:
                    out[f] = int(out[f])
                except (TypeError, ValueError):
                    out.pop(f)
        # an answer to the period question has to talk about time ("doesn't matter" sets no years)
        time_words = re.search(r"\b(old|older|oldest|new|newer|newest|recent|latest|modern|classic|classics|current|"
                               r"contemporary|vintage|retro|era|decade|century|years?)\b", message, re.I)
        for f in ("year_from", "year_to"):
            if f in out and not (decade or any(abs(out[f] - y) <= 1 for y in years)
                                 or (asked_period and time_words and out["act"] in ("answer", "refine"))):
                out.pop(f)
        if out.get("award") and not re.search(r"\b(awards?|oscars?|won|win|wins|winning|winners?|nominat\w*|prizes?)\b",
                                              message, re.I):
            out.pop("award")
        studio = STUDIO_RX.search(message)
        if studio:
            out["studio"] = studio.group(1)
        elif out.get("studio") and normalize(out["studio"]) not in text:
            out.pop("studio")
        if out.get("country") and not isinstance(out["country"], str):
            out.pop("country")
        if out.get("order") not in (None, "oldest", "newest"):
            out.pop("order")
        # empty placeholders mean "not set"
        for f in list(out):
            if f != "act" and out[f] in ("", None, [], {}):
                out.pop(f)

    @staticmethod
    def rule_act(message, bot_said=None):
        # only used when no model could be loaded: a rough guess at what the message does
        m = message.lower()
        if re.search(r"\b(recommend|suggest|what should i watch|something like|movies? like)\b", m):
            return "recommend"
        if re.search(r"\bwhy\b", m):
            return "why"
        if re.search(r"\b(more|another)\b", m):
            return "more"
        if re.search(r"\b(thanks|thank you)\b", m):
            return "thanks"
        if bot_said and bot_said.rstrip().endswith("?"):
            return "answer"
        return "refine"
