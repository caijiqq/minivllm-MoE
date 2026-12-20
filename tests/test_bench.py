import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from bench_serving import make_requests, measure, save, summarize


def test_metrics_and_files(tmp_path):
    rows = [
        dict(input_tokens=8, output_tokens=3, ttft_ms=10, tpot_ms=3, itl_ms=[2, 4], e2e_ms=17),
        dict(input_tokens=4, output_tokens=1, ttft_ms=20, tpot_ms=None, itl_ms=[], e2e_ms=21),
        dict(error="HTTP 400"),
    ]
    summary = summarize(rows, 2)
    assert summary["success_rate"] == 2 / 3
    assert summary["output_tokens_per_s"] == 2
    assert summary["total_tokens_per_s"] == 8
    assert summary["ttft_ms"]["mean"] == 15
    assert summary["tpot_ms"]["p99"] == 3
    assert summary["itl_ms"]["p95"] == 4
    report = dict(requests=rows, summary=summary)
    save(tmp_path / "test.json", report)
    save(tmp_path / "test.csv", report)
    assert json.loads((tmp_path / "test.json").read_text()) == report
    assert len((tmp_path / "test.csv").read_text().splitlines()) == 4


def test_mixed_lengths():
    args = SimpleNamespace(num_prompts=3, seed=7, input_len=[10, 20], output_len=[2, 4],
                           model="Qwen3-30B-A3B", temperature=0.6, ignore_eos=True)
    data = make_requests(args)
    assert [len(d["messages"][0]["content"]) for d in data] == [10, 20, 10]
    assert [d["max_tokens"] for d in data] == [2, 4, 2]
    assert data == make_requests(args)


def test_stream_events():
    async def run():
        chunks = [dict(choices=[dict(delta={"role": "assistant"})]),
                  dict(choices=[dict(delta={"content": "你好"})]),
                  dict(choices=[], usage=dict(prompt_tokens=10, completion_tokens=2))]

        def reply(request):
            text = "".join(f"data: {json.dumps(event)}\n\n" for event in chunks)
            return httpx.Response(200, text=text + "data: [DONE]\n\n")

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(reply)) as client:
            row = await measure(client, {})
            assert row["tpot_ms"] is None and row["itl_ms"] == []
            chunks.insert(1, dict(token_id=10, choices=[dict(delta={"content": ""})]))
            chunks[2]["token_id"] = 11
            assert len((await measure(client, {}))["itl_ms"]) == 1
            chunks.pop()
            with pytest.raises(ValueError, match="usage"):
                await measure(client, {})

    asyncio.run(run())
