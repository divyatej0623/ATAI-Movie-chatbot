#GPU_REQUIRED
# Do not rename this file. We will use main.py to run your chatbot
# during the online evaluation.
#
# Files in this folder:
#   main.py           config + Speakeasy connection (this file)
#   assistant.py      turns a message into a reply: picks the category ([FACTUAL], [REC.], [RAG], [GUARDRAILS])
#   rules.py          cheap rules: small talk, injection/toxic/unsafe/off-topic patterns, splitting
#   entities.py       finds movie/person names from the graph and masks them
#   llm.py            open-weight LLM (Qwen2.5) that labels message parts
#   replies.py        all fixed replies (refusals, small talk)
#   dialogue.py       multi-turn recommendation chat: state per room, when to ask and when to recommend
#   slots.py          reads preferences out of a message (Qwen2.5 via MLX, checked against the graph)
#   recommender.py    finds films from liked films or stated preferences, ranks and explains them
#   rag.py            AI ethics questions: search in the EU AI Act, then Magnifica Humanitas (+ course script),
#                     short grounded answer with the source
#   rag_build.py      builds rag_data/ once (pieces of the three documents + their embeddings)
#   qa.py             factual questions -> SPARQL -> answer (evaluation 2)
#   sparql_engine.py  raw SPARQL from the chat (evaluation 1)
#   kg.py, textutils.py  graph loading, label index, helpers

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from speakeasypy import Chatroom, EventType, Speakeasy, get_logger

from assistant import Assistant
from kg import load_graph

HOST = "https://speakeasy.ifi.uzh.ch"

# Replace with your group credentials (or set ATAI_BOT_USERNAME / ATAI_BOT_PASSWORD,
# or put BOT_USERNAME / BOT_PASSWORD in a local bot_credentials.py, which is not committed)
BOT_USERNAME = os.environ.get("ATAI_BOT_USERNAME", "YOUR_BOT_USERNAME")
BOT_PASSWORD = os.environ.get("ATAI_BOT_PASSWORD", "YOUR_BOT_PASSWORD")
try:
    from bot_credentials import BOT_PASSWORD, BOT_USERNAME  # noqa: F811
except ImportError:
    pass

# Nuvolos path first, then local dataset copies inside or next to the project folder
HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH_PATHS = [
    "/space_mounts/atai-hs26/dataset/graph.nt",
    os.path.join(HERE, "space_mounts", "atai-hs26", "dataset", "graph.nt"),
    os.path.join(HERE, "..", "space_mounts", "atai-hs26", "dataset", "graph.nt"),
]

logger = get_logger("speakeasy_bot")
POST_TIMEOUT_S = 15   # how long one attempt to post a reply may take
POST_TRIES = 3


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

        self.workers = {}
        self.rooms_lock = threading.Lock()
        self.answer_lock = threading.Lock()
        self.speakeasy.login()

        self.speakeasy.register_callback(
            self.on_new_message,
            EventType.MESSAGE,
        )

    def on_new_message(self, message: str, room: Chatroom):
        # every room gets its own worker, so a slow network call in one room never holds up the others;
        # messages within a room are still handled in order
        with self.rooms_lock:
            worker = self.workers.get(room.room_id)
            if worker is None:
                worker = self.workers[room.room_id] = ThreadPoolExecutor(max_workers=1)
        worker.submit(self._reply, message, room)

    def _reply(self, message: str, room: Chatroom):
        try:
            with self.answer_lock:   # the models handle one message at a time
                reply = self.assistant.answer(message, conversation_id=room.room_id)
        except Exception:
            logger.exception(f"Room: [{room.room_id}], answering failed")
            return
        for attempt in range(1, POST_TRIES + 1):
            if self._post(room, reply):
                return
            logger.warning(f"Room: [{room.room_id}], posting the reply failed (try {attempt} of {POST_TRIES})")
            time.sleep(2 * attempt)
        logger.error(f"Room: [{room.room_id}], reply lost after {POST_TRIES} tries: {reply!r}")

    @staticmethod
    def _post(room, reply):
        # the client has no timeout of its own, so the call runs in a thread we stop waiting for
        done = {}

        def send():
            try:
                room.post_messages(reply)
                done["ok"] = True
            except Exception as exc:
                done["error"] = exc

        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        thread.join(POST_TIMEOUT_S)
        if "error" in done:
            logger.warning(f"Posting failed: {done['error']}")
        return done.get("ok", False)

    def listen(self):
        self.speakeasy.start_listening()


if __name__ == "__main__":
    bot = Agent(BOT_USERNAME, BOT_PASSWORD)
    bot.listen()
