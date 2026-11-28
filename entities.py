import re

from qa import SKIP
from textutils import normalize, strip_article

# one-word labels only count with quotes or movie words nearby
MOVIE_CONTEXT = re.compile(
    r"\b(movie|movies|film|films|directed|director|cast|actor|actress|starring|genre|sequel|"
    r"soundtrack|released|watch|recommend|tell me about)\b", re.I)


class KGEntityRecognizer:
    # finds movie/person names from the graph's label index (exact matches only)

    def __init__(self, kb):
        self.kb = kb
        self.by_key = kb.by_key
        self.max_entity_tokens = min(10, max((len(key.split()) for key in self.by_key), default=1))

    def recognise(self, message: str):
        raw_tokens = list(re.finditer(r"\w+", message, flags=re.UNICODE))
        norm_tokens = [normalize(match.group()) for match in raw_tokens]

        matches = []
        used = set()
        # longest labels first
        for n in range(min(self.max_entity_tokens, len(norm_tokens)), 0, -1):
            for i in range(len(norm_tokens) - n + 1):
                positions = range(i, i + n)
                if any(pos in used for pos in positions):
                    continue
                key = strip_article(" ".join(norm_tokens[i:i + n]))
                # property labels are in the index too, but they aren't names
                entity_ids = [e for e in self.by_key.get(key) or [] if "/prop/" not in str(e)]
                # the start of a longer title counts too
                if not entity_ids and not (len(key.split()) >= 2 and self.kb.title_keys(key)):
                    continue
                if all(w in SKIP for w in key.split()):   # only filler words
                    continue

                start_char = raw_tokens[i].start()
                end_char = raw_tokens[i + n - 1].end()
                if not entity_ids:
                    # start of a longer title: only when it looks like one (capitalized)
                    if not (raw_tokens[i].group()[:1].isupper() and raw_tokens[i + n - 1].group()[:1].isupper()):
                        continue
                if len(key.split()) == 1:   # a single word needs extra evidence
                    word = message[start_char:end_char]
                    # common words and numbers are titles too, skip those
                    if key in SKIP or len(key) < 3 or key.isdigit() or not word[:1].isupper():
                        continue
                    before = message[max(0, start_char - 2):start_char]
                    after = message[end_char:end_char + 2]
                    quoted = (before.endswith(('"', "'", "“", "‘"))
                              or after.startswith(('"', "'", "”", "’")))
                    context = message[max(0, start_char - 45):end_char + 45]
                    if not (quoted or MOVIE_CONTEXT.search(context)):
                        continue

                matches.append({
                    "text": message[start_char:end_char],
                    "type": "KG_ENTITY",
                    "start": i,
                    "end": i + n,
                    "char_start": start_char,
                    "char_end": end_char,
                    "entity_ids": [str(e) for e in entity_ids or []],
                })
                used.update(positions)

        matches.sort(key=lambda item: item["start"])
        return matches

    @staticmethod
    def mask(message: str, entities):
        # replace from the back so earlier offsets stay valid
        masked = message
        for index, entity in reversed(list(enumerate(entities, start=1))):
            masked = masked[:entity["char_start"]] + f"[KG_ENTITY_{index}]" + masked[entity["char_end"]:]
        return masked
