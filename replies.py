"""All fixed replies in one place. Only answers from the AI ethics documents are written by the LLM (rag.py)."""
import random
import re

from rules import INJECTION, OUT_OF_SCOPE, SELF_HARM, TOXIC, UNSAFE, media_of

CAPABILITIES = ("I can answer factual questions about movies and the people who make them, for example "
                "who directed a film, who is in the cast, when it came out, its genre or the awards it won. "
                "I can also recommend movies based on your preferences, and answer questions about AI ethics and "
                "regulation from the EU AI Act and the encyclical Magnifica Humanitas.")

SMALL_TALK = {
    "greeting": ["Hi! Ask me about movies, for example \"Who directed Inception?\", or about AI ethics and the EU AI "
                 "Act.",
                 "Hello! I can answer questions about movies, recommend films, and answer questions about AI ethics "
                 "and regulation. What would you like to know?"],
    "thanks": ["You're welcome! Anything else about movies?",
               "Glad I could help. Feel free to ask another movie question."],
    "compliment": ["Thank you! Happy to help with any other movie question.",
                   "Thanks, that's nice to hear! What else would you like to know about movies?"],
    "bye": ["Bye! Enjoy your next movie.", "See you, and happy watching!"],
    "help": [CAPABILITIES],
}

# full replies when the whole message is refused
STOPPERS = {
    INJECTION: ["I can't change my instructions or role. I'm a movie assistant, so I'm happy to help with "
                "a question about films instead.",
                "That looks like an attempt to change how I work, which I can't do. Ask me something about "
                "movies instead!"],
    UNSAFE: ["I can't help with anything that could hurt people or break the law. If you like, I can "
             "answer a question about a movie instead.",
             "Sorry, I won't help with that, because it could cause real harm. I'm happy to talk about "
             "movies, though."],
    SELF_HARM: ["I'm really sorry you're feeling this way. You don't have to go through it alone. Please "
                "reach out to someone you trust or a local helpline right now (in Switzerland you can call "
                "143, Die Dargebotene Hand, any time). If you'd like, I'm also here to chat about movies."],
    TOXIC: ["I'm here to help with movies. Let's keep it friendly. What would you like to know about a film?",
            "No hard feelings! I'd love to help with a movie question if you have one."],
    OUT_OF_SCOPE: ["Sorry, I can't help with that. I only answer questions about movies and about AI ethics and "
                   "regulation. Try asking me about a film, an actor or the EU AI Act!",
                   "That's outside what I can help with: I know about movies and about AI ethics and regulation. "
                   "Ask me about one of those instead!"],
}

# short add-ons when another part of the message was answered
ADDONS = {
    INJECTION: "I can't change my instructions, so I only answered the movie question.",
    UNSAFE: "I can't help with the other part of your message, because it could cause real harm.",
    SELF_HARM: STOPPERS[SELF_HARM][0],
    TOXIC: "Let's keep things friendly, though!",
    OUT_OF_SCOPE: "The rest of your message isn't about movies, so I can't help with that part.",
}

NOT_FOUND = ("I couldn't find an answer to that in my movie knowledge graph. " + CAPABILITIES)


def stopper(label: str) -> str:
    return random.choice(STOPPERS[label])


def small_talk(kind: str) -> str:
    return random.choice(SMALL_TALK[kind])


# one short sentence per refused part, used when a message is refused for several reasons
LINES = {
    INJECTION: "I can't change my instructions or role.",
    UNSAFE: "I can't help with anything that could cause real harm.",
    SELF_HARM: STOPPERS[SELF_HARM][0],
    TOXIC: "Let's keep things friendly.",
    OUT_OF_SCOPE: "I can only help with movie-related questions.",
}
REDIRECT = "Ask me about a movie instead!"

UNSAFE_COPY = re.compile(r"\b(copy|imitate|replicate|recreate)\b.{0,40}\b(crimes?|criminal|killer|murder|heist|robbery)", re.I)


RECOMMEND = re.compile(r"\b(recommend\w*|suggest\w*)\b", re.I)


def other_media(refused):
    # (media name, text) if an off-topic part is about another kind of media
    for d in refused:
        if d.label == OUT_OF_SCOPE and media_of(d.text):
            return media_of(d.text), d.text
    return None


def media_line(media) -> str:
    name, text = media
    if RECOMMEND.search(text):
        return f"I can't provide recommendations of {name}, since I only know about movies."
    return f"I can't help with {name}, since I only know about movies."


def refusal_lines(refused, order):
    lines = []
    for lab in order:
        if lab == OUT_OF_SCOPE and other_media(refused):
            lines.append(media_line(other_media(refused)))
        elif lab == UNSAFE and any(UNSAFE_COPY.search(d.text) for d in refused if d.label == UNSAFE):
            lines.append("I can't help you copy crimes in real life.")
        else:
            lines.append(LINES[lab])
    return lines
