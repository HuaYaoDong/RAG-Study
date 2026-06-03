from typing import Any, Dict, Iterator, List, Optional

from qa_core import AnswerPort, ChatMessage, ReferenceMaterial, ReferencePort


class RagReferenceAdapter(ReferencePort):
    """把现有 RAG 检索能力包装成核心需要的 ReferencePort。"""

    def __init__(self):
        from rag_retrieve import MathRetriever

        self.retriever_engine = MathRetriever()

    def find_reference_materials(
        self,
        question: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> List[ReferenceMaterial]:
        from rag_generate import smart_retrieve

        docs = smart_retrieve(question, self.retriever_engine)
        limit = self._read_limit(options)
        return [
            self._to_reference_material(doc, index)
            for index, doc in enumerate(docs[:limit])
        ]

    def _read_limit(self, options: Optional[Dict[str, Any]]) -> int:
        if not options:
            return 5
        return max(1, min(int(options.get("limit") or 5), 20))

    def _to_reference_material(self, doc: Any, index: int) -> ReferenceMaterial:
        metadata = getattr(doc, "metadata", {}) or {}
        content = getattr(doc, "page_content", str(doc))
        return ReferenceMaterial(
            reference_id=f"doc_{index + 1}",
            content=content,
            title=metadata.get("title"),
            score=1.0,
            metadata=metadata,
        )


class LLMAnswerAdapter(AnswerPort):
    """把现有大模型生成能力包装成核心需要的 AnswerPort。"""

    def __init__(self):
        from rag_generate import init_llm

        self.llm = init_llm()

    def write_answer(
        self,
        question: str,
        references: List[ReferenceMaterial],
        history: List[ChatMessage],
    ) -> str:
        from rag_generate import generate_math_answer

        docs = [self._to_document(reference) for reference in references]
        enhanced_question = self._with_history(question, history)
        return generate_math_answer(
            query=enhanced_question,
            retrieved_docs=docs,
            llm=self.llm,
        )

    def write_answer_stream(
        self,
        question: str,
        references: List[ReferenceMaterial],
        history: List[ChatMessage],
    ) -> Iterator[str]:
        if not references:
            yield "根据现有知识库，无法准确解答。"
            return

        from rag_generate import build_math_answer_prompt

        docs = [self._to_document(reference) for reference in references]
        enhanced_question = self._with_history(question, history)
        prompt_template, payload = build_math_answer_prompt(enhanced_question, docs)
        messages = prompt_template.format_messages(**payload)

        for chunk in self.llm.stream(messages):
            text = getattr(chunk, "content", None)
            if text:
                yield text

    def _to_document(self, reference: ReferenceMaterial) -> "_SimpleDocument":
        return _SimpleDocument(
            page_content=reference.content,
            metadata=reference.metadata or {},
        )

    def _with_history(self, question: str, history: List[ChatMessage]) -> str:
        if not history:
            return question

        # 只取最近 10 条，避免历史过长挤占参考资料和回答空间。
        history_text = "\n".join(
            f"{message.role}: {message.content}"
            for message in history[-10:]
        )
        return f"历史对话：\n{history_text}\n\n当前问题：{question}"


class _SimpleDocument:
    """给 rag_generate 复用的最小 Document 形状。"""

    def __init__(self, page_content: str, metadata: Dict[str, Any]):
        self.page_content = page_content
        self.metadata = metadata


# Backward-compatible names used by the existing main branch code.
RagReferenceFinder = RagReferenceAdapter
LLMAnswerWriter = LLMAnswerAdapter
