from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class AskQuestionRequest:
    """核心问答请求对象。"""

    conversation_id: str
    content: str
    retrieval: Optional[Dict[str, Any]] = None
    history_limit: int = 20
    history_offset: int = 0


@dataclass
class ReferenceMaterial:
    """检索得到的参考资料，后续会用于生成答案和构造引用。"""

    reference_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 1.0


@dataclass
class ChatMessage:
    """聊天历史中的一条消息。"""

    message_id: str
    role: str
    content: str
    citations: List[Dict[str, Any]] = field(default_factory=list)
    created_at: Optional[str] = None
    feedback_rating: Optional[str] = None
    feedback_comment: Optional[str] = None


@dataclass
class AskQuestionResult:
    """核心问答结果对象。"""

    conversation_id: str
    answer: str
    references: List[ReferenceMaterial]
    user_message: ChatMessage
    assistant_message: ChatMessage

    def to_message_response(self) -> Dict[str, Any]:
        """转换为现有 API 使用的助手消息响应格式。"""
        return {
            "message_id": self.assistant_message.message_id,
            "role": self.assistant_message.role,
            "content": self.assistant_message.content,
            "citations": self.assistant_message.citations,
            "created_at": self.assistant_message.created_at,
        }


class ReferenceFinder(Protocol):
    """查找参考资料的能力接口。"""

    def find_references(
        self,
        request: AskQuestionRequest,
        chat_history: List[ChatMessage],
    ) -> List[ReferenceMaterial]:
        ...


class AnswerWriter(Protocol):
    """根据问题、聊天记录和参考资料生成回答的能力接口。"""

    def write_answer(
        self,
        request: AskQuestionRequest,
        chat_history: List[ChatMessage],
        references: List[ReferenceMaterial],
    ) -> str:
        ...


class MessageStore(Protocol):
    """读写聊天消息的能力接口。"""

    def save_user_message(self, request: AskQuestionRequest) -> ChatMessage:
        ...

    def get_chat_messages(self, request: AskQuestionRequest) -> List[ChatMessage]:
        ...

    def save_assistant_message(
        self,
        request: AskQuestionRequest,
        answer: str,
        references: List[ReferenceMaterial],
    ) -> ChatMessage:
        ...


class AskService:
    """清晰表达问答主流程的核心服务。"""

    def __init__(
        self,
        reference_finder: ReferenceFinder,
        answer_writer: AnswerWriter,
        message_store: MessageStore,
    ) -> None:
        self.reference_finder = reference_finder
        self.answer_writer = answer_writer
        self.message_store = message_store

    def ask_question(self, request: AskQuestionRequest) -> AskQuestionResult:
        """收到问题 -> 获取聊天记录 -> 查找参考资料 -> 生成回答 -> 保存回答 -> 返回结果。"""
        user_message = self.message_store.save_user_message(request)
        chat_history = self.message_store.get_chat_messages(request)
        references = self.reference_finder.find_references(request, chat_history)
        answer = self.answer_writer.write_answer(request, chat_history, references)
        assistant_message = self.message_store.save_assistant_message(request, answer, references)

        return AskQuestionResult(
            conversation_id=request.conversation_id,
            answer=answer,
            references=references,
            user_message=user_message,
            assistant_message=assistant_message,
        )
