from datetime import timedelta
from typing import Any, Dict

from temporalio import workflow


@workflow.defn
class QAWorkflow:
    # Temporal 工作流版本的问答链路；顺序与 qa_service.answer_question 基本一致。
    @workflow.run
    async def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        activity_timeout = timedelta(minutes=10)

        # 1. 先保存用户消息，确保即使后续生成失败也能追踪到用户问题。
        await workflow.execute_activity(
            "save_user_message_activity",
            payload,
            start_to_close_timeout=activity_timeout,
        )
        # 2. 检索知识库，得到后续生成答案所需的上下文。
        retrieved_docs = await workflow.execute_activity(
            "retrieve_documents_activity",
            payload,
            start_to_close_timeout=activity_timeout,
        )
        # 3. 调用大模型生成答案。
        answer = await workflow.execute_activity(
            "generate_answer_activity",
            {
                "content": payload["content"],
                "retrieved_docs": retrieved_docs,
            },
            start_to_close_timeout=activity_timeout,
        )
        # 4. 保存助手答案和引用，并把保存后的消息作为工作流结果返回。
        return await workflow.execute_activity(
            "save_assistant_message_activity",
            {
                "conversation_id": payload["conversation_id"],
                "answer": answer,
                "retrieved_docs": retrieved_docs,
            },
            start_to_close_timeout=activity_timeout,
        )
