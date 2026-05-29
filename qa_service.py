import os
import uuid
from threading import Lock
from typing import Any, Dict, Iterator, List, Optional

from qa_core import (
    AnswerWriter,
    AskQuestionRequest,
    AskService,
    ChatMessage,
    MessageStore,
    ReferenceFinder,
    ReferenceMaterial,
)
from qa_models import RetrievalConfig
from qa_storage import (
    create_conversation,
    create_message,
    get_conversation,
    list_conversations,
    list_messages,
)


_RAG_LOCK = Lock()
# RAG 组件初始化成本较高，使用模块级缓存让整个进程复用同一套 retriever 和 LLM。
_RETRIEVER_ENGINE = None
_LLM = None


def _get_rag_runtime():
    # 懒加载 RAG 运行时，首次问答时才真正初始化知识库检索器和大模型客户端。
    global _LLM, _RETRIEVER_ENGINE

    with _RAG_LOCK:
        if _RETRIEVER_ENGINE is None or _LLM is None:
            from rag_generate import init_llm
            from rag_retrieve import MathRetriever

            _RETRIEVER_ENGINE = MathRetriever()
            _LLM = init_llm()

    return _RETRIEVER_ENGINE, _LLM


def save_user_message(conversation_id: str, content: str) -> Dict[str, Any]:
    # 业务层对存储层的轻封装，统一由这里保存用户消息。
    return create_message(conversation_id, "user", content)


def create_new_conversation(title: Optional[str] = None) -> Dict[str, Any]:
    return create_conversation(title)


def get_existing_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    return get_conversation(conversation_id)


def list_existing_conversations(limit: int, offset: int) -> List[Dict[str, Any]]:
    return list_conversations(limit=limit, offset=offset)


def _serialize_doc(doc: Any, index: int) -> Dict[str, Any]:
    # 把 LangChain Document 一类对象转成普通 dict，方便 Temporal、API 和 SQLite 之间传递。
    metadata = getattr(doc, "metadata", {}) or {}
    content = getattr(doc, "page_content", str(doc))
    return {
        "doc_id": f"doc_{index + 1}",
        "content": content,
        "metadata": metadata,
        "score": 1.0,
    }


def retrieve_documents(content: str, retrieval: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    # 根据用户问题检索知识库，并按前端传入的 limit 截断结果。
    from rag_generate import smart_retrieve

    retriever_engine, _ = _get_rag_runtime()
    docs = smart_retrieve(content, retriever_engine)

    limit = 5
    if retrieval:
        limit = int(retrieval.get("limit") or limit)
    limit = max(1, min(limit, 20))

    return [_serialize_doc(doc, index) for index, doc in enumerate(docs[:limit])]


class _RetrievedDoc:
    # generate_math_answer 期望类似 Document 的对象，这个轻量类用于从 dict 还原必要字段。
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.page_content = content
        self.metadata = metadata


def generate_answer(content: str, retrieved_docs: List[Dict[str, Any]]) -> str:
    # 非流式生成：把检索结果交给 RAG 生成函数，一次性拿到完整答案。
    from rag_generate import generate_math_answer

    _, llm = _get_rag_runtime()
    docs = [
        _RetrievedDoc(doc.get("content", ""), doc.get("metadata", {}))
        for doc in retrieved_docs
    ]
    return generate_math_answer(query=content, retrieved_docs=docs, llm=llm)


def stream_answer(content: str, retrieved_docs: List[Dict[str, Any]]) -> Iterator[str]:
    # 流式生成：逐块 yield LLM 输出，供 FastAPI SSE 接口实时推给前端。
    if not retrieved_docs:
        yield "根据现有知识库，无法准确解答。"
        return

    from rag_generate import build_math_answer_prompt

    _, llm = _get_rag_runtime()
    docs = [
        _RetrievedDoc(doc.get("content", ""), doc.get("metadata", {}))
        for doc in retrieved_docs
    ]
    prompt_template, payload = build_math_answer_prompt(content, docs)
    messages = prompt_template.format_messages(**payload)

    for chunk in llm.stream(messages):
        text = getattr(chunk, "content", None)
        if text:
            yield text


def _source_id_from_metadata(metadata: Dict[str, Any], fallback: str) -> str:
    # 优先使用显式 source_id；没有时用教材层级字段拼出可读的来源路径。
    if metadata.get("source_id"):
        return str(metadata["source_id"])

    parts = [
        str(metadata.get(key)).strip()
        for key in ("Chapter", "Section", "Topic", "Sub_Topic")
        if metadata.get(key)
    ]
    return " / ".join(parts) if parts else fallback


def build_citations(retrieved_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # 把检索到的文档转成答案引用，保存后可在前端展示“参考来源”。
    citations = []
    for index, doc in enumerate(retrieved_docs):
        metadata = doc.get("metadata", {}) or {}
        content = doc.get("content", "")
        source_id = _source_id_from_metadata(metadata, doc.get("doc_id", f"doc_{index + 1}"))
        title = metadata.get("title") or source_id
        citations.append(
            {
                "citation_id": f"citation_{uuid.uuid4().hex[:12]}",
                "source_type": str(metadata.get("source_type") or "course_content"),
                "source_id": source_id,
                "title": str(title) if title else None,
                "snippet": _build_snippet(content),
                "score": float(doc.get("score") or 1.0),
            }
        )
    return citations


def _build_snippet(content: str, max_length: int = 420) -> Optional[str]:
    # 引用摘要最多保留 max_length 字符，并避免把 $$ 数学公式截成半段。
    if not content:
        return None

    snippet = content.strip()
    if len(snippet) <= max_length:
        return snippet

    snippet = snippet[:max_length].rstrip()
    if snippet.count("$$") % 2 == 1:
        last_math = snippet.rfind("$$")
        snippet = snippet[:last_math].rstrip()
    return f"{snippet}..."


def save_assistant_message(
    conversation_id: str,
    content: str,
    retrieved_docs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    # 保存助手答案时同步生成 citations，这样历史记录能回放答案依据。
    citations = build_citations(retrieved_docs)
    return create_message(conversation_id, "assistant", content, citations)


def _chat_message_from_dict(message: Dict[str, Any]) -> ChatMessage:
    return ChatMessage(
        message_id=message["message_id"],
        role=message["role"],
        content=message["content"],
        citations=message.get("citations") or [],
        created_at=message.get("created_at"),
        feedback_rating=message.get("feedback_rating"),
        feedback_comment=message.get("feedback_comment"),
    )


def _reference_from_doc(doc: Dict[str, Any]) -> ReferenceMaterial:
    return ReferenceMaterial(
        reference_id=doc.get("doc_id") or f"doc_{uuid.uuid4().hex[:12]}",
        content=doc.get("content", ""),
        metadata=doc.get("metadata", {}) or {},
        score=float(doc.get("score") or 1.0),
    )


def _doc_from_reference(reference: ReferenceMaterial) -> Dict[str, Any]:
    return {
        "doc_id": reference.reference_id,
        "content": reference.content,
        "metadata": reference.metadata,
        "score": reference.score,
    }


class QaReferenceFinder(ReferenceFinder):
    # ReferenceFinder 的项目适配器：复用现有 RAG 检索函数。
    def find_references(
        self,
        request: AskQuestionRequest,
        chat_history: List[ChatMessage],
    ) -> List[ReferenceMaterial]:
        docs = retrieve_documents(request.content, request.retrieval)
        return [_reference_from_doc(doc) for doc in docs]


class QaAnswerWriter(AnswerWriter):
    # AnswerWriter 的项目适配器：复用现有 RAG 生成函数。
    def write_answer(
        self,
        request: AskQuestionRequest,
        chat_history: List[ChatMessage],
        references: List[ReferenceMaterial],
    ) -> str:
        docs = [_doc_from_reference(reference) for reference in references]
        return generate_answer(request.content, docs)


class QaMessageStore(MessageStore):
    # MessageStore 的项目适配器：复用现有 SQLite 存储函数。
    def save_user_message(self, request: AskQuestionRequest) -> ChatMessage:
        message = create_message(request.conversation_id, "user", request.content)
        return _chat_message_from_dict(message)

    def get_chat_messages(self, request: AskQuestionRequest) -> List[ChatMessage]:
        messages = list_messages(
            request.conversation_id,
            limit=request.history_limit,
            offset=request.history_offset,
        )
        return [_chat_message_from_dict(message) for message in messages]

    def save_assistant_message(
        self,
        request: AskQuestionRequest,
        answer: str,
        references: List[ReferenceMaterial],
    ) -> ChatMessage:
        docs = [_doc_from_reference(reference) for reference in references]
        message = save_assistant_message(request.conversation_id, answer, docs)
        return _chat_message_from_dict(message)


def build_ask_service() -> AskService:
    return AskService(
        reference_finder=QaReferenceFinder(),
        answer_writer=QaAnswerWriter(),
        message_store=QaMessageStore(),
    )


def answer_question(
    conversation_id: str,
    content: str,
    retrieval: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # 非流式问答入口委托给核心服务，核心流程集中在 AskService.ask_question()。
    request = AskQuestionRequest(
        conversation_id=conversation_id,
        content=content,
        retrieval=retrieval,
    )
    return build_ask_service().ask_question(request).to_message_response()


def prepare_stream_answer(
    conversation_id: str,
    content: str,
    retrieval: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    # 流式接口先保存用户问题并完成检索，随后由 stream_answer 持续产出答案片段。
    save_user_message(conversation_id, content)
    return retrieve_documents(content, retrieval)


def list_conversation_messages(conversation_id: str, limit: int, offset: int) -> List[Dict[str, Any]]:
    return list_messages(conversation_id, limit=limit, offset=offset)


def normalize_retrieval(retrieval: Optional[RetrievalConfig]) -> Optional[Dict[str, Any]]:
    # 兼容 Pydantic v1/v2，把请求模型统一转成普通 dict。
    if retrieval is None:
        return None

    if hasattr(retrieval, "model_dump"):
        return retrieval.model_dump()
    return retrieval.dict()


def temporal_enabled() -> bool:
    # 默认优先尝试 Temporal；设置 QA_USE_TEMPORAL=0/false/no/off 可完全关闭。
    return os.getenv("QA_USE_TEMPORAL", "true").lower() not in {"0", "false", "no", "off"}


def temporal_required() -> bool:
    # required 模式下 Temporal 失败会直接报错，不再降级到本地同步执行。
    return os.getenv("QA_USE_TEMPORAL", "true").lower() == "required"
