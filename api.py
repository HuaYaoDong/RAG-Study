import os
import json
import uuid
from typing import AsyncIterator, List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from qa_models import (
    ConversationResponse,
    CreateConversationRequest,
    HistoryMessageResponse,
    MessageResponse,
    SendMessageRequest,
)
from qa_app import (
    ask_question,
    find_conversation,
    get_conversation_history,
    get_conversations,
    parse_reference_options,
    prepare_streaming_question,
    save_streamed_answer,
    start_conversation,
    temporal_enabled,
    temporal_required,
    write_answer_stream,
)


app = FastAPI(title="RAG Study QA API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/frontend")
def frontend() -> FileResponse:
    return FileResponse(os.path.join(os.path.dirname(__file__), "frontend_test.html"))


@app.post("/conversations", response_model=ConversationResponse)
def create_conversation_endpoint(request: CreateConversationRequest) -> dict:
    return start_conversation(request.title)


@app.get("/conversations", response_model=List[ConversationResponse])
def list_conversations_endpoint(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> List[dict]:
    return get_conversations(limit=limit, offset=offset)


@app.get("/conversations/{conversation_id}", response_model=ConversationResponse)
def get_conversation_endpoint(conversation_id: str) -> dict:
    conversation = find_conversation(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="conversation 不存在")
    return conversation


def _ensure_conversation_exists(conversation_id: str) -> None:
    if not find_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="conversation 不存在")


async def _start_temporal_workflow(payload: dict):
    from temporalio.client import Client

    temporal_address = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
    task_queue = os.getenv("TEMPORAL_TASK_QUEUE", "qa-task-queue")
    client = await Client.connect(temporal_address)
    return await client.start_workflow(
        "QAWorkflow",
        payload,
        id=f"qa-{payload['conversation_id']}-{uuid.uuid4().hex}",
        task_queue=task_queue,
    )


async def _answer_with_best_available_runtime(payload: dict) -> dict:
    if temporal_enabled():
        try:
            handle = await _start_temporal_workflow(payload)
        except Exception:
            if temporal_required():
                raise
        else:
            # Workflow 一旦启动，后续失败不能再本地重跑，否则可能重复保存用户问题。
            return await handle.result()

    # 本地降级时也只调用已经装配好的问答核心，API 不直接碰 RAG/存储实现。
    return ask_question(
        conversation_id=payload["conversation_id"],
        question=payload["content"],
        reference_options=payload.get("retrieval"),
    )


@app.post("/conversations/{conversation_id}/messages", response_model=MessageResponse)
async def send_message(conversation_id: str, request: SendMessageRequest) -> dict:
    _ensure_conversation_exists(conversation_id)
    payload = {
        "conversation_id": conversation_id,
        "content": request.content,
        "retrieval": parse_reference_options(request.retrieval),
    }

    try:
        return await _answer_with_best_available_runtime(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/conversations/{conversation_id}/messages/stream")
async def send_message_stream(conversation_id: str, request: SendMessageRequest) -> StreamingResponse:
    _ensure_conversation_exists(conversation_id)

    async def event_stream() -> AsyncIterator[str]:
        full_content = ""
        try:
            retrieval = parse_reference_options(request.retrieval)
            prepared = prepare_streaming_question(conversation_id, request.content, retrieval)
            for chunk in write_answer_stream(prepared):
                full_content += chunk
                yield f"event: message\ndata: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"

            saved_message = save_streamed_answer(prepared, full_content)
            yield f"event: citations\ndata: {json.dumps({'citations': saved_message.get('citations', [])}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
        finally:
            yield "event: done\ndata: {\"done\": true}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/conversations/{conversation_id}/messages", response_model=List[HistoryMessageResponse])
def get_messages(
    conversation_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> List[dict]:
    return get_conversation_history(conversation_id, limit=limit, offset=offset)
