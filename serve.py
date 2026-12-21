"""Chat Completions 服务。整个服务共用一份模型和一个调度循环。"""
import argparse
import json
import time
import uuid
from contextlib import aclosing, asynccontextmanager
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from myvllm.engine.async_engine import AsyncEngine
from myvllm.sampling_parameters import SamplingParams


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(default=64, gt=0)
    temperature: float = Field(default=0.6, gt=1e-10, le=2)
    stream: bool = False
    stream_options: dict | None = None
    ignore_eos: bool = False  # 压测时可固定输出长度


class StreamDecoder:
    """每条 SSE 请求独享。Qwen3 ByteLevel 只需重解码可能含残缺 UTF-8 的尾段。"""

    def __init__(self, tokenizer, mode):
        self.tokenizer = tokenizer
        self.incremental = mode == "incremental"
        self.start = 0  # 尚未确认完整的第一个 token
        self.sent = 0   # 尾段内已经发出的字符数

    def delta(self, tokens, final=False):
        if self.incremental:
            text = self.tokenizer.backend_tokenizer.decode(tokens[self.start:], skip_special_tokens=True)
        else:
            text = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        # 末尾的替换字符可能在下一步拼成完整字符。请求结束时按原样输出。
        ready = text if final else text.rstrip("\ufffd")
        delta = ready[self.sent:]
        self.sent = len(ready)
        if self.incremental and ready == text:
            self.start = len(tokens)
            self.sent = 0
        return delta


def create_app(engine, name="Qwen3-30B-A3B", detokenizer="incremental"):
    tokenizer = engine.tokenizer
    driver = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await driver.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": "minivllm"}
        ]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        if body.model != name:
            raise HTTPException(404, f"模型名应为 {name}")
        ids = tokenizer.apply_chat_template(
            [msg.model_dump() for msg in body.messages], tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        if not ids or len(ids) + body.max_tokens > driver.max_length:
            raise HTTPException(400, "输入加 max_tokens 超出上下文长度")

        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=name)
        tokens = []
        params = SamplingParams(temperature=body.temperature, max_tokens=body.max_tokens,
                                ignore_eos=body.ignore_eos)
        output = driver.generate(ids, params)

        def decode():
            return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        def usage():
            return dict(prompt_tokens=len(ids), completion_tokens=len(tokens),
                        total_tokens=len(ids) + len(tokens))

        def finish_reason():
            eos = not body.ignore_eos and tokens[-1] == engine.scheduler.eos
            return "stop" if eos else "length"

        if not body.stream:
            async with aclosing(output):
                async for token in output:
                    if await request.is_disconnected():
                        return
                    tokens.append(token)
            message = dict(role="assistant", content=decode())
            choice = dict(index=0, message=message, finish_reason=finish_reason())
            return dict(**meta, object="chat.completion", choices=[choice], usage=usage())

        def event(choices, **extra):
            data = dict(**meta, object="chat.completion.chunk", choices=choices, **extra)
            return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

        async def stream():
            yield event([dict(index=0, delta={"role": "assistant"}, finish_reason=None)])
            decoder = StreamDecoder(tokenizer, detokenizer)
            async with aclosing(output):
                async for token in output:
                    tokens.append(token)
                    delta = {"content": decoder.delta(tokens)}
                    # 每次采样一个事件，token_id 让压测端区分采样和纯协议事件。
                    yield event([dict(index=0, delta=delta, finish_reason=None)], token_id=token)
            tail = decoder.delta(tokens, final=True)
            delta = {"content": tail} if tail else {}
            yield event([dict(index=0, delta=delta, finish_reason=finish_reason())])
            if (body.stream_options or {}).get("include_usage"):
                yield event([], usage=usage())
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    from main import DEFAULT_MODEL, build_config
    from myvllm.engine.llm_engine import LLMEngine

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-seqs", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--world-size", type=int, choices=[1, 2], default=1)
    parser.add_argument("--attention-dp", action="store_true", help="双卡按请求分配 Attention，MoE 用 AG/RS")
    parser.add_argument("--prefill-overlap", action="store_true", help="双卡 Attention DP 下分两块重叠 MoE 通信和计算")
    parser.add_argument("--expert-map", help="静态专家布局 JSON，默认按编号连续分片")
    parser.add_argument("--moe-backend", choices=["torch", "triton"], default="torch")
    parser.add_argument("--enforce-eager", action="store_true", help="关闭 Decode CUDA Graph")
    parser.add_argument("--detokenizer", choices=["incremental", "full"], default="incremental",
                        help="SSE 流式解码，full 每步重新解码全部输出")
    args = parser.parse_args()
    config = build_config(args.model, args.max_seqs, args.max_length, args.world_size,
                          args.moe_backend, args.enforce_eager, args.attention_dp, args.expert_map,
                          prefill_overlap=args.prefill_overlap)
    if args.max_seqs < 1 or not 2 <= args.max_length <= config["moe"].max_position_embeddings:
        parser.error("检查 --max-seqs 和 --max-length 是否在模型范围内")

    engine = LLMEngine(config)
    uvicorn.run(create_app(engine, detokenizer=args.detokenizer), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
