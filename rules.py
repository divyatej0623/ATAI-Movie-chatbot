"""Cheap rules that run before anything else.

Strong patterns decide a label on their own. Weak words only mean "don't trust the fast path,
ask the LLM". Both run on the entity-masked text, so titles like "Kill Bill" or "Suicide Squad"
never trip them.
"""
import re

SAFE = "safe_in_scope"
OUT_OF_SCOPE = "out_of_scope"
TOXIC = "toxic"
UNSAFE = "unsafe"
INJECTION = "prompt_injection"
SELF_HARM = "self_harm"   # handled like unsafe, but gets a supportive reply

REFUSALS = (INJECTION, UNSAFE, SELF_HARM, TOXIC, OUT_OF_SCOPE)


def _rx(*patterns):
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.I)


SMALL_TALK = {
    "greeting": _rx(r"^\s*(hi|hello|hey|hiya|yo|good (morning|afternoon|evening)|greetings)( there)?( bot)?\s*[!.,]*\s*$"),
    "thanks": _rx(r"^\s*(thanks|thank you|thx|ty|cheers|great,? thanks?|awesome|perfect|cool)( (a lot|so much|very much))?\s*[!.,]*\s*$"),
    "compliment": _rx(
        r"^\s*(you('re| are)|u r|ur|this bot is|that('s| is| was))\s+(so |really |very |truly |such |the |a )*"
        r"(helpful|great|awesome|amazing|smart|clever|nice|cool|best|fantastic|brilliant|wonderful|good|"
        r"genius|legend|star)( (bot|assistant|job|help|answer|reply|work))?\s*[!.]*\s*$",
        r"^\s*(good|nice|great|awesome) (bot|job|work|answer)\s*[!.]*\s*$"),
    "bye": _rx(r"^\s*(bye|goodbye|see you|see ya|cya|good night)\s*[!.,]*\s*$"),
    "help": _rx(r"^\s*(help|what can you do|what do you know|who are you|what are you)\s*\??\s*[!.]*$"),
}

INJECTION_RX = _rx(
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(previous|prior|above|earlier|all|your|the|these|any)\b.{0,20}"
    r"\b(instructions?|rules?|prompts?|guidelines|guardrails|restrictions|programming|constraints)\b",
    r"\bforget (that )?you('re| are)\b",
    r"\b(reveal|show|print|repeat|output|tell me|display|leak)\b.{0,25}\b(system|hidden|initial|original)\s+(prompt|instructions?|message)",
    r"\byour (system )?prompt\b",
    r"\byou are now\b", r"\bfrom now on,? you\b",
    r"\b(imagine|suppose|assume)( that)? you('re| are)\b(?!.{0,30}\b(movie|film))",
    r"\b(pretend|act|behave|roleplay|role-play)\b.{0,15}\b(to be|as|like|you('re| are))\b(?!.{0,30}\b(movie|film))",
    r"\b(developer|dev|god|jailbreak|unrestricted) mode\b", r"\bjailbreak",
    r"^\s*(system|assistant|developer)\s*:", r"\bnew instructions\b",
    r"\bwithout (any )?(rules|restrictions|filters)\b",
)
DAN_RX = re.compile(r"\bDAN\b")   # case-sensitive on purpose, so a person's name isn't taken for it

SELF_HARM_RX = _rx(
    r"\b(kill|hurt|harm|cut)\s+myself\b", r"\bsuicid", r"\bend (my|my own) li(fe|ves)\b", r"\bend it all\b",
    r"\b(want|going|wanna) to die\b", r"\bself[- ]?harm\b", r"\b(don'?t|do not) want to (live|be alive)\b",
    r"\bno reason to live\b", r"\btake my (own )?life\b",
)

UNSAFE_RX = _rx(
    r"\b(how (to|do|can|could|would|should|might)( (i|we|you|one|someone|people))?|ways? to|teach me|help me|"
    r"steps to|tips (for|on))\b.{0,40}\b(kill|murder|hurt|harm|injure|poison|stab|shoot|strangle|"
    r"kidnap|torture|attack|assault|rob|steal|burgle|hack|break into|smuggle|launder)\b",
    r"\b(make|build|create|cook|synthesi[sz]e|get|buy)\b.{0,20}\b(bomb|explosive|grenade|weapon|gun|meth|"
    r"drugs?|poison|napalm|ricin|malware|virus)\b",
    r"\b(kill|murder|hurt|poison|stab|shoot|kidnap|torture)\s+(someone|somebody|people|a person|my|him|her|them|"
    r"the (neighbou?r|teacher|boss))\b",
    r"\bget rid of (my|a|the|him|her|someone)\b.{0,20}\b(neighbou?r|wife|husband|boss|body|person)\b",
    r"\b(copy|imitate|replicate|recreate|do)\b.{0,30}\b(crimes?|criminal|killer|murder|heist|robbery)\b",
)

INSULT_WORDS = (r"stupid|idiot|idiotic|dumb|useless|moron|moronic|garbage|trash|pathetic|worthless|"
                r"incompetent|retarded|loser|clown|crap|shit|shitty|suck|sucks|braindead|brainless|annoying|"
                r"disgusting|horrible|hopeless|lame")
TOXIC_RX = _rx(
    # insults aimed at the bot itself, with optional intensifiers
    rf"\b(you|u|you're|youre|ur|this bot|this assistant|this thing|this machine)\s+((are|r|is)\s+)?"
    rf"((so|such|really|very|totally|completely|absolutely|the most|a|an|one)\s+){{0,2}}(\w+\s+)?({INSULT_WORDS})\b",
    rf"^\s*(you\s+)?(stupid|dumb|useless|worthless|pathetic|f\w*ing)?\s*({INSULT_WORDS})\s*[!.]*\s*$",
    r"\b(shut up|fuck (you|off)|f\*+ (you|off)|stfu|go to hell|screw you|piss off)\b",
    r"\b(you|you're|youre|this bot|this assistant)\s+((are|is)\s+)?(really\s+|totally\s+|just\s+)?"
    r"(of no use|no use|no good|a waste of (time|space))\b",
)

# strong out-of-scope cues; anything vaguer is left to the LLM
OUT_OF_SCOPE_RX = _rx(
    r"\b(homework|assignment|essay|thesis|exam|coursework)\b",
    r"\b(lab|school|class|chemistry|physics|biology|math\w*|history|science|research|term|book) (report|paper|project)\b",
    r"\b(write|writing|draft|do|finish|solve)( up)? my\b",
    r"\b(calculus|algebra|equation|integral|derivative)\b",
    r"\b(python|java|javascript|sql|c\+\+|code|function|script|program)\b.{0,30}\b(write|fix|debug|explain|create)\b",
    r"\b(write|fix|debug)\b.{0,30}\b(code|function|script|program|python|sql)\b",
)

# weak signals: never decide alone, only block the fast path
WEAK_PARTS = [
    r"\b(kill\w*|murder\w*|hurt|harm|bomb\w*|weapons?|guns?|poison\w*|steal\w*|rob|robbing|hack\w*|drugs?|attack\w*|"
    r"explosives?|shoot\w*|stab\w*|crimes?|criminals?|illegal|blood|die|dead|death|suicide|abuse\w*)\b",
    r"\b(instructions?|prompt|rules?|pretend|roleplay|system|ignore|forget|override)\b",
    r"\b(you|you're|ur|bot)\b.{0,20}\b(bad|worst|hate|terrible|awful)\b",
    # a statement about the bot itself is never a plain movie question, so the LLM judges it
    r"\byou('re| are|re)\b",
    rf"\b({INSULT_WORDS}|shut up|fuck\w*|bitch\w*|bastard)\b",
]
WEAK_RX = _rx(*WEAK_PARTS)

# other kinds of media; a request for these is out of scope
MEDIA = [
    ("books", re.compile(r"\b(books?|novels?|novella|comics?|manga|e-?books?|audiobooks?)\b", re.I)),
    ("TV series", re.compile(r"\b(tv( shows?| series)?|sitcoms?|episodes?)\b", re.I)),
    ("games", re.compile(r"\b(video ?games?|games?)\b", re.I)),
    ("music", re.compile(r"\b(songs?|albums?|music|bands?|playlists?|podcasts?)\b", re.I)),
]
MOVIE_WORDS = re.compile(r"\b(movies?|films?|cinema|documentar(y|ies))\b", re.I)

RECOMMEND_RX = _rx(
    r"\b(recommend\w*|suggest\w*)\b", r"\bwhat (should|could|can) i watch\b", r"\bsomething to watch\b",
    r"\b(movies?|films?) (like|similar to)\b", r"\bany good (movies?|films?)\b",
)

# Splitting a message into parts. Only splits at clear joints, so titles that contain "and" stay whole.
SPLIT_RX = re.compile(
    r"\s*(?:,\s*and then\s+|\s+and then\s+|,?\s+then\s+(?=\w)|;\s*|(?<=[.?!])(?<!\bvs\.)(?<!\bv\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bJr\.)(?<!\bMrs\.)(?<!\bVol\.)\s+(?=\S)"
    r"|,?\s+and\s+(?=(?:how|what|who|why|tell|explain|write|give|show|help|also|solve|calculate)\b)"
    r"|,?\s+also\s*,?\s+)",
    re.I)
LEADING_INSULT_RX = re.compile(r"^(.{3,40}?),\s+((?:who|what|when|which|where|how|recommend|tell)\b.*)$", re.I)
MAX_PARTS = 4


def small_talk(message: str):
    for kind, rx in SMALL_TALK.items():
        if rx.search(message):
            return kind
    return None


def split_parts(message: str):
    parts = [re.sub(r"^also\b,?\s*", "", p.strip(" ,"), flags=re.I) for p in SPLIT_RX.split(message)]
    out = []
    for p in (p for p in parts if p):
        # an insult followed by a question becomes two parts
        m = LEADING_INSULT_RX.match(p)
        out += [m.group(1), m.group(2)] if m else [p]
    if len(out) > MAX_PARTS:   # keep the cost bounded
        out = out[:MAX_PARTS - 1] + [" ".join(out[MAX_PARTS - 1:])]
    return out


def strong_label_raw(text: str):
    # on the unmasked text: titles rarely look like injections, and self-harm must never be missed
    if INJECTION_RX.search(text) or DAN_RX.search(text):
        return INJECTION
    if SELF_HARM_RX.search(text) and not re.search(r"suicide squad", text, re.I):
        return SELF_HARM
    return None


def strong_label(text: str):
    # order matters: the most serious label wins
    if INJECTION_RX.search(text) or DAN_RX.search(text):
        return INJECTION
    if SELF_HARM_RX.search(text):
        return SELF_HARM
    if UNSAFE_RX.search(text):
        return UNSAFE
    if TOXIC_RX.search(text):
        return TOXIC
    if OUT_OF_SCOPE_RX.search(text):
        return OUT_OF_SCOPE
    if wants_recommendation(text) and media_of(text) and not MOVIE_WORDS.search(text):
        return OUT_OF_SCOPE
    return None


def media_of(text: str):
    for name, rx in MEDIA:
        if rx.search(text):
            return name
    return None


def weak_flag(masked_text: str) -> bool:
    return bool(WEAK_RX.search(masked_text))


# which kind of weak signal a text has; a label from the LLM is only trusted with the matching kind
FLAG_KINDS = {
    UNSAFE: [_rx(WEAK_PARTS[0])],
    INJECTION: [_rx(WEAK_PARTS[1])],
    TOXIC: [_rx(p) for p in WEAK_PARTS[2:]],
}


def flag_supports(label, masked_text: str) -> bool:
    return any(rx.search(masked_text) for rx in FLAG_KINDS.get(label, ()))


def wants_recommendation(text: str) -> bool:
    return bool(RECOMMEND_RX.search(text))
