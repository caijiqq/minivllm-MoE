"""用流式 Chat Completions 做闭环并发或开环 Poisson 压测。"""
import argparse
import asyncio
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx


def bgl_prompts(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    # 用一个单 token 的用户消息测出服务端聊天模板的开销。
    sample = tokenizer.apply_chat_template(
        [dict(role="user", content="0")], tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    budget = args.max_input_tokens - (len(sample) - 1)
    instruction = "分析以下系统日志，判断是否存在异常，简要说明异常类型和相关组件。\n"
    if budget <= len(tokenizer.encode(instruction, add_special_tokens=False)):
        raise ValueError("输入长度不足以容纳 BGL 指令和日志")

    # 按文件大小等分，每段只读窗口所需的部分。首尾可能是半行，第一列为告警标签。
    path = Path(args.dataset_path)
    stride = path.stat().st_size // args.num_prompts
    prompts = []
    with path.open("rb") as f:
        for i in range(args.num_prompts):
            f.seek(i * stride)
            lines = f.read(min(stride, budget * 8)).splitlines()[1:-1]
            logs = b"\n".join(line.split(None, 1)[1] for line in lines if line.strip())
            ids = tokenizer.encode(instruction + logs.decode("utf-8", errors="replace"), add_special_tokens=False)
            if len(ids) < budget:
                raise ValueError("BGL 窗口过短，请减小请求数或输入长度")
            prompts.append(tokenizer.decode(ids[:budget]))
    random.Random(args.seed).shuffle(prompts)
    return prompts


def make_requests(args):
    # Qwen3 的数字逐位分词。每次换一段数字，避免所有请求共享同一长前缀。
    rng = random.Random(args.seed)
    prompts = bgl_prompts(args) if getattr(args, "dataset", "random") == "bgl" else None
    requests = []
    for i in range(args.num_prompts):
        n = args.input_len[i % len(args.input_len)]
        limit = args.output_len[i % len(args.output_len)]
        text = prompts[i] if prompts else "".join(rng.choices("0123456789", k=n))
        body = dict(model=args.model, messages=[dict(role="user", content=text)],
                    temperature=args.temperature, max_tokens=limit, stream=True,
                    stream_options={"include_usage": True})
        if args.ignore_eos:
            body["ignore_eos"] = True
        requests.append(body)
    return requests


async def measure(client, body):
    start = perf_counter()
    times, usage = [], None
    token_events = False
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.is_error:
            detail = (await response.aread())[:200].decode(errors="replace")
            raise ValueError(f"HTTP {response.status_code}: {detail}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            if "token_id" in event:
                token_events = True
                times.append(perf_counter())
            elif not token_events and event["choices"] and event["choices"][0]["delta"].get("content"):
                times.append(perf_counter())
        else:
            raise ValueError("SSE 在 [DONE] 前中断")

    if not usage or not times:
        raise ValueError("缺少 usage 或输出事件")
    n = usage["completion_tokens"]
    # 对通用 API 只能观察文本块，不能把网络分包当成逐 token 采样。
    gaps = []
    if token_events and len(times) == n:
        gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    return dict(input_tokens=usage["prompt_tokens"], output_tokens=n,
                ttft_ms=(times[0] - start) * 1000,
                tpot_ms=(times[-1] - times[0]) * 1000 / (n - 1) if gaps else None, itl_ms=gaps,
                e2e_ms=(perf_counter() - start) * 1000)


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    result = {"mean": mean(values)}
    for p in (50, 95, 99):
        result[f"p{p}"] = values[math.ceil(len(values) * p / 100) - 1]
    return {k: round(v, 3) for k, v in result.items()}


def summarize(rows, elapsed):
    ok = [r for r in rows if "error" not in r]
    inputs = sum(r["input_tokens"] for r in ok)
    outputs = sum(r["output_tokens"] for r in ok)
    summary = dict(requests=len(rows), succeeded=len(ok), success_rate=len(ok) / len(rows),
                   elapsed_s=elapsed, requests_per_s=len(ok) / elapsed,
                   output_tokens_per_s=outputs / elapsed, total_tokens_per_s=(inputs + outputs) / elapsed)
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        summary[key] = distribution([r[key] for r in ok if r[key] is not None])
    summary["itl_ms"] = distribution([gap for r in ok for gap in r["itl_ms"]])
    return summary


async def run(args):
    requests = make_requests(args)
    rng = random.Random(args.seed)
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=300, limits=limits, trust_env=False) as client:
        for _ in range(args.warmup):
            await measure(client, requests[0])

        async def send(i):
            body = requests[i]
            row = dict(index=i, max_tokens=body["max_tokens"], start_s=perf_counter() - start)
            if getattr(args, "dataset", "random") == "random":
                row["input_digits"] = len(body["messages"][0]["content"])
            try:
                row.update(await measure(client, body))
            except (httpx.HTTPError, ValueError, KeyError) as error:
                row["error"] = str(error)
            return row

        start = perf_counter()
        if args.request_rate:
            # 开环。按绝对到达时间发请求，不等待上一条完成。
            tasks = []
            arrival = start
            for i in range(len(requests)):
                await asyncio.sleep(max(0, arrival - perf_counter()))
                tasks.append(asyncio.create_task(send(i)))
                arrival += rng.expovariate(args.request_rate)
            rows = await asyncio.gather(*tasks)
        else:
            # 闭环。每个客户端完成一条才领取下一条。
            work = iter(range(len(requests)))
            rows = []

            async def worker():
                for i in work:
                    rows.append(await send(i))

            await asyncio.gather(*(worker() for _ in range(args.max_concurrency)))
            rows.sort(key=lambda row: row["index"])
        return rows, perf_counter() - start


def save(path, report):
    rows = report["requests"]
    path = Path(path)
    if path.suffix == ".csv":
        fields = ["index", "input_digits", "max_tokens", "start_s", "input_tokens", "output_tokens",
                  "ttft_ms", "tpot_ms", "itl_ms", "e2e_ms", "error"]
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="Qwen3-30B-A3B")
    parser.add_argument("--dataset", choices=["random", "bgl"], default="random")
    parser.add_argument("--dataset-path", help="LogHub 原始 BGL.log")
    parser.add_argument("--tokenizer", help="按长度筛选时使用的本地 Qwen3 目录")
    parser.add_argument("--max-input-tokens", type=int, help="含模板的输入长度，BGL 截取日志窗口")
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--input-len", type=int, nargs="+", default=[128], help="用户消息的数字位数，可填多个长度")
    parser.add_argument("--output-len", type=int, nargs="+", default=[32])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-concurrency", type=int, default=4)
    mode.add_argument("--request-rate", type=float, help="Poisson 到达率，单位为请求/秒")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", help="保存到新的 .json 或 .csv 文件")
    args = parser.parse_args()
    if args.dataset != "random" and not args.dataset_path:
        parser.error("BGL 需要 --dataset-path")
    if args.dataset == "bgl" and args.max_input_tokens is None:
        parser.error("BGL 需要 --max-input-tokens 和 --tokenizer")
    if args.max_input_tokens is not None and (args.max_input_tokens < 1 or not args.tokenizer or args.dataset == "random"):
        parser.error("--max-input-tokens 应为正数，限 BGL 且需要 --tokenizer")
    if min(args.num_prompts, args.max_concurrency, *args.input_len, *args.output_len) < 1:
        parser.error("请求数、并发数和输入输出长度应为正数")
    if args.warmup < 0 or not 1e-10 < args.temperature <= 2:
        parser.error("预热次数应非负，temperature 应在 (1e-10, 2] 内")
    if args.request_rate is not None and args.request_rate <= 0:
        parser.error("请求到达率应为正数")

    try:
        rows, elapsed = asyncio.run(run(args))
    except ValueError as error:
        parser.error(str(error))
    summary = summarize(rows, elapsed)
    print(json.dumps(summary, indent=2))
    if args.output:
        save(args.output, dict(config=vars(args), summary=summary, requests=rows))
    errors = [r["error"] for r in rows if "error" in r]
    if errors:
        raise SystemExit(f"{len(errors)} 条请求失败，首个错误为 {errors[0]}")


if __name__ == "__main__":
    main()
