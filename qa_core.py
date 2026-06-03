from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class AskQuestionRequest:
    """一次问答核心流程需要的最小输入。"""

    conversation_id: str
    question: str
    reference_options: Optional[Dict[str, Any]] = None


@dataclass
class ReferenceMaterial:
    """核心可理解的参考资料格式，屏蔽 LangChain Document 等外部对象。"""

    reference_id: str
    content: str
    title: Optional[str] = None
    score: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatMessage:
    """核心可理解的聊天记录格式，屏蔽数据库里的行结构。"""

    role: str
    content: str


@dataclass
class AskQuestionResult:
    """一次问答完成后返回给外层入口的结果。"""

    message_id: str
    answer: str
    references: List[ReferenceMaterial]
    citations: List[Dict[str, Any]]
    created_at: str


@dataclass
class PreparedQuestion:
    """已经完成历史读取、问题保存和参考资料查找的提问上下文。"""

    conversation_id: str
    question: str
    references: List[ReferenceMaterial]
    history: List[ChatMessage]


class ReferencePort(ABC):
    """核心声明的能力边界：根据问题找到参考资料。"""

    @abstractmethod
    def find_reference_materials(
        self,
        question: str,
        options: Optional[Dict[str, Any]] = None,
    ) -> List[ReferenceMaterial]:
        pass


class AnswerPort(ABC):
    """核心声明的能力边界：根据问题、参考资料和历史记录写出回答。"""

    @abstractmethod
    def write_answer(
        self,
        question: str,
        references: List[ReferenceMaterial],
        history: List[ChatMessage],
    ) -> str:
        pass

    def write_answer_stream(
        self,
        question: str,
        references: List[ReferenceMaterial],
        history: List[ChatMessage],
    ) -> Iterator[str]:
        yield self.write_answer(
            question=question,
            references=references,
            history=history,
        )


class MessageStorePort(ABC):
    """核心声明的能力边界：保存问题、读取历史、保存回答。"""

    @abstractmethod
    def save_user_question(self, conversation_id: str, question: str) -> None:
        pass

    @abstractmethod
    def get_conversation_history(self, conversation_id: str) -> List[ChatMessage]:
        pass

    @abstractmethod
    def save_assistant_answer(
        self,
        conversation_id: str,
        answer: str,
        references: List[ReferenceMaterial],
    ) -> AskQuestionResult:
        pass


class AskService:
    """问答核心：只编排一次问答，不关心数据库、API、RAG 或 LLM 的具体实现。"""

    def __init__(
        self,
        reference_finder: ReferencePort,
        answer_writer: AnswerPort,
        message_store: MessageStorePort,
    ):
        self.reference_finder = reference_finder
        self.answer_writer = answer_writer
        self.message_store = message_store

    def ask_question(self, request: AskQuestionRequest) -> AskQuestionResult:
        prepared = self.prepare_question(request)
        answer = self.answer_writer.write_answer(
            question=prepared.question,
            references=prepared.references,
            history=prepared.history,
        )

        return self.save_answer(
            prepared=prepared,
            answer=answer,
        )

    def prepare_question(self, request: AskQuestionRequest) -> PreparedQuestion:
        question = request.question.strip()
        if not question:
            raise ValueError("question 不能为空")

        # 先读取历史，避免把当前问题重复放进本轮生成上下文。
        history = self.message_store.get_conversation_history(request.conversation_id)

        # 用户问题落库属于消息存储能力，核心只要求这件事发生。
        self.message_store.save_user_question(
            conversation_id=request.conversation_id,
            question=question,
        )

        references = self.reference_finder.find_reference_materials(
            question=question,
            options=request.reference_options,
        )
        return PreparedQuestion(
            conversation_id=request.conversation_id,
            question=question,
            references=references,
            history=history,
        )

    def write_answer_stream(self, prepared: PreparedQuestion) -> Iterator[str]:
        return self.answer_writer.write_answer_stream(
            question=prepared.question,
            references=prepared.references,
            history=prepared.history,
        )

    def save_answer(
        self,
        prepared: PreparedQuestion,
        answer: str,
    ) -> AskQuestionResult:
        return self.message_store.save_assistant_answer(
            conversation_id=prepared.conversation_id,
            answer=answer,
            references=prepared.references,
        )


# Backward-compatible names used by the existing main branch code.
ReferenceFinder = ReferencePort
AnswerWriter = AnswerPort
MessageStore = MessageStorePort
