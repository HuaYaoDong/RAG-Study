from functools import lru_cache
from typing import Any, Dict, Iterator, Optional

from message_store_adapter import SQLiteMessageStoreAdapter
from qa_core import AskQuestionRequest, AskQuestionResult, AskService, PreparedQuestion
from qa_models import RetrievalConfig
from qa_storage import (
    create_conversation,
    get_conversation,
    list_conversations,
    list_messages,
)
from rag_adapters import LLMAnswerAdapter, RagReferenceAdapter


@lru_cache(maxsize=1)
def get_ask_service() -> AskService:
    """统一装配外部依赖，让 API 和 Temporal 使用同一套问答核心。"""

    return AskService(
        reference_finder=RagReferenceAdapter(),
        answer_writer=LLMAnswerAdapter(),
        message_store=SQLiteMessageStoreAdapter(),
    )


def start_conversation(title: Optional[str] = None) -> Dict[str, Any]:
    return create_conversation(title)


def find_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    return get_conversation(conversation_id)


def get_conversations(limit: int, offset: int):
    return list_conversations(limit=limit, offset=offset)


def get_conversation_history(conversation_id: str, limit: int, offset: int):
    return list_messages(conversation_id, limit=limit, offset=offset)


def parse_reference_options(retrieval: Optional[RetrievalConfig]) -> Optional[Dict[str, Any]]:
    """把 API 层的 Pydantic 对象转成核心和 Adapter 都能读懂的普通字典。"""

    if retrieval is None:
        return None
    if hasattr(retrieval, "model_dump"):
        return retrieval.model_dump()
    return retrieval.dict()


def temporal_enabled() -> bool:
    import os

    return os.getenv("QA_USE_TEMPORAL", "true").lower() not in {"0", "false", "no", "off"}


def temporal_required() -> bool:
    import os

    return os.getenv("QA_USE_TEMPORAL", "true").lower() == "required"


def ask_question(
    conversation_id: str,
    question: str,
    reference_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result = get_ask_service().ask_question(
        AskQuestionRequest(
            conversation_id=conversation_id,
            question=question,
            reference_options=reference_options,
        )
    )
    return {
        "message_id": result.message_id,
        "role": "assistant",
        "content": result.answer,
        "citations": result.citations,
        "created_at": result.created_at,
    }


def prepare_streaming_question(
    conversation_id: str,
    question: str,
    reference_options: Optional[Dict[str, Any]] = None,
) -> PreparedQuestion:
    return get_ask_service().prepare_question(
        AskQuestionRequest(
            conversation_id=conversation_id,
            question=question,
            reference_options=reference_options,
        )
    )


def write_answer_stream(prepared: PreparedQuestion) -> Iterator[str]:
    return get_ask_service().write_answer_stream(prepared)


def save_streamed_answer(prepared: PreparedQuestion, answer: str) -> Dict[str, Any]:
    result = get_ask_service().save_answer(prepared=prepared, answer=answer)
    return answer_result_to_response(result)


def answer_result_to_response(result: AskQuestionResult) -> Dict[str, Any]:
    return {
        "message_id": result.message_id,
        "role": "assistant",
        "content": result.answer,
        "citations": result.citations,
        "created_at": result.created_at,
    }
