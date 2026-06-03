import uuid
from typing import Any, Dict, List, Optional

from qa_core import AskQuestionResult, ChatMessage, MessageStorePort, ReferenceMaterial
from qa_storage import create_message, list_recent_messages


class SQLiteMessageStoreAdapter(MessageStorePort):
    """把现有 SQLite 存储函数包装成核心需要的 MessageStorePort。"""

    def __init__(self, history_limit: int = 20):
        self.history_limit = history_limit

    def save_user_question(self, conversation_id: str, question: str) -> None:
        # 核心不关心 create_message 怎么落库，这里负责调用真实存储函数。
        create_message(conversation_id, "user", question)

    def get_conversation_history(self, conversation_id: str) -> List[ChatMessage]:
        rows = list_recent_messages(conversation_id, limit=self.history_limit)
        return [
            ChatMessage(
                role=row["role"],
                content=row["content"],
            )
            for row in rows
        ]

    def save_assistant_answer(
        self,
        conversation_id: str,
        answer: str,
        references: List[ReferenceMaterial],
    ) -> AskQuestionResult:
        citations = [
            self._reference_to_citation(reference, index)
            for index, reference in enumerate(references)
        ]
        message = create_message(
            conversation_id=conversation_id,
            role="assistant",
            content=answer,
            citations=citations,
        )

        return AskQuestionResult(
            message_id=message["message_id"],
            answer=message["content"],
            references=references,
            citations=message.get("citations", []),
            created_at=message["created_at"],
        )

    def _reference_to_citation(
        self,
        reference: ReferenceMaterial,
        index: int,
    ) -> Dict[str, Any]:
        metadata = reference.metadata or {}
        return {
            "citation_id": f"citation_{uuid.uuid4().hex[:12]}",
            "source_type": str(metadata.get("source_type") or "course_content"),
            "source_id": self._source_id(reference, index),
            "title": reference.title or self._source_id(reference, index),
            "snippet": self._build_snippet(reference.content),
            "score": float(reference.score or 1.0),
        }

    def _source_id(self, reference: ReferenceMaterial, index: int) -> str:
        metadata = reference.metadata or {}
        if metadata.get("source_id"):
            return str(metadata["source_id"])

        parts = [
            str(metadata.get(key)).strip()
            for key in ("Chapter", "Section", "Topic", "Sub_Topic")
            if metadata.get(key)
        ]
        return " / ".join(parts) if parts else reference.reference_id or f"doc_{index + 1}"

    def _build_snippet(self, content: str, max_length: int = 420) -> Optional[str]:
        if not content:
            return None

        snippet = content.strip()
        if len(snippet) <= max_length:
            return snippet

        snippet = snippet[:max_length].rstrip()
        # 避免截断后留下半个 LaTeX 块，前端展示会更稳定。
        if snippet.count("$$") % 2 == 1:
            snippet = snippet[: snippet.rfind("$$")].rstrip()
        return f"{snippet}..."


# Backward-compatible name used by the existing main branch code.
SQLiteMessageStore = SQLiteMessageStoreAdapter
