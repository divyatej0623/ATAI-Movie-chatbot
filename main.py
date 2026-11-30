#GPU_REQUIRED
# Do not rename this file. We will use main.py to run your chatbot
# during the online evaluation.
#
# Files in this folder:
#   main.py           config + Speakeasy connection (this file)
#   assistant.py      turns a message into a reply (guardrails + routing)
#   rules.py          cheap rules: small talk, injection/toxic/unsafe/off-topic patterns, splitting
#   entities.py       finds movie/person names from the graph and masks them
#   llm.py            open-weight LLM (Qwen2.5) that labels message parts
#   replies.py        all fixed replies (refusals, small talk)
#   dialogue.py       multi-turn recommendation chat: state per room, when to ask and when to recommend
#   slots.py          reads preferences out of a message (Qwen2.5 via MLX, checked against the graph)
#   recommender.py    finds films from liked films or stated preferences, ranks and explains them
#   qa.py             factual questions -> SPARQL -> answer (evaluation 2)
#   sparql_engine.py  raw SPARQL from the chat (evaluation 1)
#   kg.py, textutils.py  graph loading, label index, helpers

import os

from speakeasypy import Chatroom, EventType, Speakeasy, get_logger

from assistant import Assistant
from kg import load_graph

HOST = "https://speakeasy.ifi.uzh.ch"

# Replace with your group credentials
BOT_USERNAME = "ScarletFadingWolf"
BOT_PASSWORD = "YOUR_BOT_PASSWORD"

# Nuvolos path first, then a local copy of the dataset next to the project folder
HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH_PATHS = [
    "/space_mounts/atai-hs26/dataset/graph.nt",
    os.path.join(HERE, "..", "space_mounts", "atai-hs26", "dataset", "graph.nt"),
]

logger = get_logger("speakeasy_bot")


def graph_path() -> str:
    if os.environ.get("ATAI_GRAPH"):
        return os.environ["ATAI_GRAPH"]
    for path in GRAPH_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"graph.nt not found in {GRAPH_PATHS}")


class Agent:
    def __init__(self, username, password):
        graph_file = graph_path()
        self.assistant = Assistant(
            load_graph(graph_file, logger),
            logger,
            data_dir=os.path.dirname(graph_file),
        )

        self.speakeasy = Speakeasy(
            host=HOST,
            username=username,
            password=password,
            logger=logger,
        )

        self.speakeasy.login()

        self.speakeasy.register_callback(
            self.on_new_message,
            EventType.MESSAGE,
        )

    def on_new_message(self, message: str, room: Chatroom):
        try:
            room.post_messages(self.assistant.answer(message, conversation_id=room.room_id))
        except Exception:
            logger.exception(f"Room: [{room.room_id}], Reply Failed")

    def listen(self):
        self.speakeasy.start_listening()


if __name__ == "__main__":
    bot = Agent(BOT_USERNAME, BOT_PASSWORD)
    bot.listen()
