from typing import Any, Dict, List

from temporalio import activity

from qa_service import (
    generate_answer,
    retrieve_documents,
    save_assistant_message,
    save_user_message,
)


@activity.defn(name="save_user_message_activity")
def save_user_message_activity(payload: Dict[str, Any]) -> Dict[str, Any]:
    # Temporal activity：保存用户问题，作为工作流的第一步。
    return save_user_message(payload["conversation_id"], payload["content"])


@activity.defn(name="retrieve_documents_activity")
def retrieve_documents_activity(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Temporal activity：根据用户问题检索知识库，结果会传给后续生成步骤。
    return retrieve_documents(payload["content"], payload.get("retrieval"))


@activity.defn(name="generate_answer_activity")
def generate_answer_activity(payload: Dict[str, Any]) -> str:
    # Temporal activity：使用检索结果调用大模型生成答案。
    return generate_answer(payload["content"], payload.get("retrieved_docs", []))


@activity.defn(name="save_assistant_message_activity")
def save_assistant_message_activity(payload: Dict[str, Any]) -> Dict[str, Any]:
    # Temporal activity：保存助手答案，并把检索文档转换成 citations 一起落库。
    return save_assistant_message(
        payload["conversation_id"],
        payload["answer"],
        payload.get("retrieved_docs", []),
    )
