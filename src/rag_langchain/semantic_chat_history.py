import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# Last few turns stay verbatim in the prompt. Everything older is embedded.
RECENT_TURNS = 6
# Only the closest older messages come back, not the whole session.
RETRIEVAL_K = 4
# Separate from the blog chunks stored in the default namespace.
NAMESPACE = "chat-history"


class SemanticChatHistory:
    """RAG over one chat session.

    Messages that fall out of the recent window are embedded and stored with
    ``session_id``. A new user question searches only that session and returns
    the top matches, then the prompt is recent turns plus those matches.
    """

    def __init__(
        self,
        session_id: str,
        recent_turns: int = RECENT_TURNS,
        k: int = RETRIEVAL_K,
    ):
        self.session_id = session_id
        self.recent_turns = recent_turns
        self.k = k
        self._recent: list[dict] = []
        self._next_turn = 0
        print(os.getenv("OPENAI_API_KEY"))
        embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
        self.store = PineconeVectorStore(
            index_name=os.getenv("INDEX_NAME"),
            embedding=embeddings,
            namespace=NAMESPACE,
        )

    def add(self, role: str, content: str) -> None:
        self._recent.append(
            {"role": role, "content": content, "turn": self._next_turn}
        )
        self._next_turn += 1
        self._archive_overflow()

    def context_for(self, latest_user_prompt: str) -> str:
        """Build the prompt context for a new user message.

        The new message is not stored here. Call ``add`` after the assistant
        replies so this question is not retrieved as if it were old history.
        """
        older = self._search(latest_user_prompt)
        older_text = "\n".join(_format_hit(doc) for doc in older) or "(none)"
        recent_text = (
            "\n".join(_format_message(message) for message in self._recent) or "(none)"
        )
        return (
            "Earlier messages related to this question:\n"
            f"{older_text}\n\n"
            "Recent conversation:\n"
            f"{recent_text}\n\n"
            f"user: {latest_user_prompt}"
        )

    def _archive_overflow(self) -> None:
        overflow = len(self._recent) - self.recent_turns
        print("overflow: ", overflow, "recent_turns: ", self.recent_turns, "session_id: ", self.session_id)
        if overflow <= 0:
            return

        leaving = self._recent[:overflow]
        self.store.add_documents(
            [
                Document(
                    page_content=f"{message['role']}: {message['content']}",
                    metadata={
                        "session_id": self.session_id,
                        "role": message["role"],
                        "turn": message["turn"],
                    },
                )
                for message in leaving
            ],
            ids=[f"{self.session_id}:{message['turn']}" for message in leaving],
        )
        print(self.store)
        self._recent = self._recent[overflow:]

    def _search(self, query: str) -> list[Document]:
        hits = self.store.similarity_search(
            query,
            k=self.k,
            filter={"session_id": self.session_id},
            namespace=NAMESPACE,
        )
        return sorted(hits, key=lambda doc: int(doc.metadata.get("turn", 0)))


def _format_message(message: dict) -> str:
    return f"{message['role']}: {message['content']}"


def _format_hit(doc: Document) -> str:
    turn = doc.metadata.get("turn", "?")
    return f"[turn {turn}] {doc.page_content}"


if __name__ == "__main__":
    history = SemanticChatHistory(session_id="demo-session")

    # Early topic. Enough later turns push these out of the recent window.
    history.add("user", "The bronze discount tier is 30 percent off the catalog price.")
    history.add("assistant", "Bronze takes 30 percent off. Silver is 20 and gold is 10.")
    history.add("user", "We are using Pinecone index embedding-index for the blog.")
    history.add("assistant", "The blog chunks use cosine similarity and 1536 dimensions.")

    # Later topic. These six stay in the prompt as the recent conversation.
    history.add("user", "Switch the loader to chunking_strategy basic.")
    history.add("assistant", "Basic chunking merges elements up to max_characters.")
    history.add("user", "Keep the last few chat turns in the prompt.")
    history.add("assistant", "Older turns should be fetched from the vector store.")
    history.add("user", "Filter those older turns by session_id.")
    history.add("assistant", "A search must not return messages from another session.")

    print(history.context_for("What discount did we set for the bronze tier?"))
