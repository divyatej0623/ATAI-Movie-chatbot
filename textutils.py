import re
import unicodedata


def normalize(text) -> str:
    # lowercase, drop accents + punctuation, squash spaces
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_article(text: str) -> str:
    stripped = re.sub(r"^(the|a|an) ", "", text)
    return stripped or text


def key_of(text) -> str:
    return strip_article(normalize(text))


def plural(noun: str, n: int) -> str:
    # only the first part of a phrase gets pluralized
    if n == 1:
        return noun
    head, sep, tail = noun.partition(" of ")
    if head.endswith("y") and head[-2:-1] not in "aeiou":
        head = head[:-1] + "ies"
    else:
        head += "s"
    return head + sep + tail


def join_and(items) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"
