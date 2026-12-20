import json

from fastapi.testclient import TestClient
from test_async import make_engine
from serve import create_app


class TinyTokenizer:
    def apply_chat_template(self, messages, **options):
        return [1, 2, 3, 4]

    def decode(self, ids, **options):
        # 模拟一个汉字的 UTF-8 字节分两次到达。
        return ["", "\ufffd", "中", "中文"][len(ids)]


def test_chat():
    engine = make_engine()
    engine.tokenizer = TinyTokenizer()
    body = dict(model="Qwen3-30B-A3B", messages=[dict(role="user", content="你好")], max_tokens=3)
    path = "/v1/chat/completions"
    with TestClient(create_app(engine)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/models").json()["data"][0]["id"] == "Qwen3-30B-A3B"
        assert client.post(path, json=dict(body, model="unknown")).status_code == 404
        assert client.post(path, json=dict(body, max_tokens=20)).status_code == 400
        assert client.post(path, json=dict(body, temperature=0)).status_code == 422
        answer = client.post(path, json=body).json()
        choice = answer["choices"][0]
        assert choice["message"]["content"] == "中文"
        assert choice["finish_reason"] == "length"
        body.update(stream=True, stream_options={"include_usage": True})
        lines = [line[6:] for line in client.post(path, json=body).iter_lines() if line]
        assert lines.pop() == "[DONE]"
        events = [json.loads(line) for line in lines]
        assert events.pop()["usage"] == answer["usage"] == dict(
            prompt_tokens=4, completion_tokens=3, total_tokens=7)
        assert events[-1]["choices"][0]["finish_reason"] == "length"
        chunks = [e for e in events if "token_id" in e]
        assert [e["choices"][0]["delta"]["content"] for e in chunks] == ["", "中", "文"]
        engine.scheduler.eos = chunks[0]["token_id"]
        body.update(stream=False)
        assert client.post(path, json=body).json()["choices"][0]["finish_reason"] == "stop"
    assert engine.scheduler.is_finished()
