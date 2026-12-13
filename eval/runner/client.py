"""模型客户端。

- `GLMClient`：走智谱的 Anthropic 兼容端点（默认 glm-5.2），与 forecast_agent 同路径。
- `AzureResponsesClient`：走本机免 key Azure Responses 代理，用于 GPT-5.6-SOL。
- `LocalChatClient`：走本机 `:4242` 的 OpenAI Chat Completions 兼容代理。
- `LiteLLMClient`：走公司 LiteLLM 网关（OpenAI 兼容），跨厂商面板用；费用取网关返回的
  `x-litellm-response-cost`，并记录实际服务的模型版本号。
- `ZhipuClient`：智谱官方 OpenAI 兼容端点（glm-5.3 等），费用按官方价目表算。
- `DeepSeekClient`：DeepSeek 官方端点（deepseek-v4-pro 等），费用按请求时刻的高峰/非高峰价算。
- `MockClient`：以 oracle 为基础按给定单步错误率注入错误，用来端到端验证流水线，
  并作为"已知 p 的合成模型"检验 H@k 拟合与 hazard 估计是否无偏。

成本记账一律从 API 返回的 usage 取；mock 用 tiktoken 估算。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from task_generator.core.budget import ntok
from task_generator.core.util import rng_for

# 每百万 token 价格（美元）：(输入, 输出) 或 (输入, 输出, 缓存命中的输入)。
# 只在 API 不回报费用时使用（官方端点）；网关的费用以账单为准。
PRICES = {
    # z.ai 官方价目表，2026-10-30 查询（docs.z.ai/guides/overview/pricing）
    "glm-5.3": (1.40, 4.40, 0.26),
    "glm-5.2": (1.40, 4.40, 0.26),
    "glm-4.6": (0.29, 1.14),
    # 当前通道由 Azure 内部资源提供。费率未对外定义，不伪造美元数。
    "gpt-5.6-sol": (0.0, 0.0),
    "mock": (0.0, 0.0),
}


@dataclass
class Usage:
    prompt_tok: int = 0
    completion_tok: int = 0
    reasoning_tok: int = 0
    wall_ms: float = 0.0
    calls: int = 0
    # 命中提示缓存的输入 token（OpenAI 口径 prompt_tokens_details.cached_tokens）
    cached_tok: int = 0
    # 网关报的实际费用（美元）。跨厂商时 reasoning token 口径不一致（Gemini 不返回），
    # 所以成本单位用网关账单，不用 token × 价目表。
    cost_usd: float = 0.0

    def add(self, o: "Usage") -> None:
        self.prompt_tok += o.prompt_tok
        self.completion_tok += o.completion_tok
        self.reasoning_tok += o.reasoning_tok
        self.wall_ms += o.wall_ms
        self.calls += o.calls
        self.cached_tok += o.cached_tok
        self.cost_usd += o.cost_usd

    def usd(self, model: str) -> float:
        if self.cost_usd:
            return self.cost_usd
        pin, pout, *rest = PRICES.get(model, (0.0, 0.0))
        pcache = rest[0] if rest else pin
        fresh = self.prompt_tok - self.cached_tok
        out = self.completion_tok + self.reasoning_tok
        return (fresh * pin + self.cached_tok * pcache + out * pout) / 1e6


@dataclass
class Reply:
    text: str
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None  # "max_tokens" ⇒ 预算耗尽，不是执行错误（V2 护栏）
    # 要随这条回复一起放回历史的端点专用字段（Gemini 的 thought signature），协议层原样附在
    # 助手消息上；不进 transcript。
    meta: dict | None = None
    # API 返回的思考文本（DeepSeek / GLM / Gemini includeThoughts）；仅用于留痕分析，不进历史。
    reasoning: str | None = None


class AzureResponsesClient:
    """GPT-5.6-SOL through the local keyless Azure Responses proxy.

    The proxy owns Azure AD authentication and backend failover.  This client
    deliberately speaks the Responses wire format directly instead of routing
    through a Chat Completions compatibility layer: reasoning effort and usage
    accounting then match the actual deployment, and no API key is required.
    """

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529)
    # 4xx 一般不该重试（多半是请求写错），但**部署抖动**会以 404 DeploymentNotFound 出现：
    # 2026-08-11 实测 `gpt-5.4-pro` 连跑 50 步全对，第 51 步 404，而当时手工连测三次都是 200。
    # 那条 run 被正确标成 infra_status=failed（数据没被污染），但白费了 4,600 秒模型时间。
    #
    # ⚠️ 同一个错误文本也表示「从未部署」（`gpt-5` 就是，永久 404）。所以只做**有界**重试：
    # 抖动能恢复；永久未部署的模型在第 1 步花掉几十秒后清晰失败，冒烟测就能抓到。
    RETRY_BODY_CODES = ("DeploymentNotFound",)
    EFFORTS = {"minimal", "low", "medium", "high", "max"}

    def _retryable(self, response) -> bool:
        """这个响应该不该重试。抽成方法是为了让测试能打**真的**这条路径。

        先前的测试只断言 `RETRY_BODY_CODES` 这个常量存在、然后在测试里自己把判断重写了一遍 ——
        于是请求循环完全不理这个常量，测试照样通过。又一个不会失败的检查。
        """
        if response.status_code in self.RETRY_STATUS:
            return True
        return response.status_code == 404 and any(
            c in response.text for c in self.RETRY_BODY_CODES)

    def __init__(
        self,
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "high",
        max_retries: int = 6,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 300.0,
        base_url: str | None = None,
        service_tier: str | None = "priority",
    ):
        import httpx

        # `None` = 该部署不支持推理参数，请求里整个省掉（见 respond() 的说明）
        if reasoning_effort is not None and reasoning_effort not in self.EFFORTS:
            raise ValueError(f"unsupported reasoning effort: {reasoning_effort}")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.service_tier = service_tier
        self.max_retries = max_retries
        self.retry_base = retry_base_seconds
        self.base_url = (
            base_url or os.environ.get("AZURE_GPT56_BASE_URL", "http://127.0.0.1:9877")
        ).rstrip("/")
        self.cli = httpx.Client(timeout=timeout_s, headers={"Authorization": "Bearer dummy"})
        self.warnings: list[str] = []

    @staticmethod
    def _output_text(payload: dict) -> str:
        chunks = []
        for item in payload.get("output") or []:
            if item.get("type") != "message":
                continue
            for content in item.get("content") or []:
                if content.get("type") in ("output_text", "text") and content.get("text"):
                    chunks.append(content["text"])
        return "".join(chunks)

    @staticmethod
    def _render_structured(text: str, marker: str) -> str:
        try:
            obj = json.loads(text)
        except (TypeError, ValueError):
            return text
        if marker == "SIG" and isinstance(obj, dict) and isinstance(obj.get("sig"), list):
            return "SIG: " + " ".join(str(int(x)) for x in obj["sig"])
        if marker == "STATE" and isinstance(obj, dict) and "state" in obj:
            state = str(obj["state"])
            if state.lstrip().startswith("STATE:"):
                state = state[state.find("STATE:") + len("STATE:") :].lstrip("\r\n ")
            return "STATE:\n" + state
        return text

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        oracle: str | None = None,
        marker: str = "SIG",
        schema: dict | None = None,
    ) -> Reply:
        del oracle  # 真实模型绝不可见 oracle
        body: dict = {
            "model": self.model,
            "input": [
                {"role": m["role"], "content": str(m.get("content", ""))} for m in messages
            ],
            "max_output_tokens": max_tokens,
            "store": False,
        }
        # 非推理型部署（gpt-4o / gpt-4.1 …）会对 `reasoning.effort` 直接返回 HTTP 400
        # `unsupported_parameter`。要跨模型比断裂曲线就必须能把这个参数**省掉**，
        # 而不是给每个模型硬编码一张支持表——省掉时同时把档位记为 None，避免
        # 报表里把「不支持推理」和「推理档位=high」混成一格（那正是 runs-tuzi 作废的原因）。
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.service_tier:
            body["service_tier"] = self.service_tier
        if schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "report_state",
                    "schema": schema,
                    "strict": True,
                }
            }

        t0 = time.perf_counter()
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.cli.post(f"{self.base_url}/responses", json=body)
                if self._retryable(response) and attempt < self.max_retries:
                    time.sleep(min(self.retry_base * (2**attempt), 45.0))
                    continue
                if response.status_code >= 400:
                    # Preserve validation details in resumable experiment rows.
                    raise RuntimeError(
                        f"Azure Responses HTTP {response.status_code}: {response.text[:1000]}"
                    )
                payload = response.json()
                break
            except Exception as exc:  # httpx exposes several transport subclasses
                last = exc
                if isinstance(exc, RuntimeError) and str(exc).startswith("Azure Responses HTTP"):
                    raise
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if (status in self.RETRY_STATUS or status is None) and attempt < self.max_retries:
                    time.sleep(min(self.retry_base * (2**attempt), 45.0))
                    continue
                raise
        else:  # pragma: no cover
            raise last if last else RuntimeError("Azure Responses retries exhausted")

        ms = (time.perf_counter() - t0) * 1000
        text = self._output_text(payload)
        if schema is not None:
            text = self._render_structured(text, marker)
        usage = payload.get("usage") or {}
        output = int(usage.get("output_tokens") or 0)
        details = usage.get("output_tokens_details") or {}
        reasoning = int(details.get("reasoning_tokens") or 0)
        incomplete = payload.get("incomplete_details") or {}
        stop = incomplete.get("reason") if payload.get("status") == "incomplete" else None
        if stop == "max_output_tokens":
            stop = "max_tokens"
        return Reply(
            text=text,
            usage=Usage(
                int(usage.get("input_tokens") or 0),
                max(output - reasoning, 0),
                reasoning,
                ms,
                1,
            ),
            stop_reason=stop or payload.get("status"),
        )


class GLMClient:
    """GLM via 智谱的 **Anthropic 兼容端点**（与 forecast_agent 同一条已验证的路径）。

    要点（全部来自 forecast_agent 的实测教训）：
    - key 读 `GLM_API_KEY`（兼容 `ZHIPU_API_KEY`）；base_url = /api/anthropic；
    - **配额与同机其他检出共享**：实测 48 并发 -> 41 次 `429 rate_limit_error 1302`。
      本 runner 本身是串行的，但仍按 429/5xx 重试并做确定性退避（不用 random，
      以免破坏可复现性）；
    - thinking 开关走 extra_body，若端点不接受则自动降级为不带该参数并记一次警告。
    """

    BASE = "https://open.bigmodel.cn/api/anthropic"
    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529)

    def __init__(
        self,
        model: str = "glm-5.2",
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 6,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 1200.0,
    ):
        import anthropic

        key = os.environ.get("GLM_API_KEY") or os.environ.get("ZHIPU_API_KEY")
        if not key:
            raise RuntimeError("缺少 GLM_API_KEY / ZHIPU_API_KEY")
        base = os.environ.get("GLM_BASE_URL", self.BASE)
        self.cli = anthropic.Anthropic(api_key=key, base_url=base, max_retries=0, timeout=timeout_s)
        self.model, self.b, self.temperature = model, thinking_budget, temperature
        self.max_retries, self.retry_base = max_retries, retry_base_seconds
        self._thinking_ok = thinking_budget is not None
        self.warnings: list[str] = []

    @staticmethod
    def _status(exc: Exception) -> int | None:
        for obj in (exc, getattr(exc, "response", None)):
            c = getattr(obj, "status_code", None) or getattr(obj, "status", None)
            if isinstance(c, int):
                return c
        return None

    def _backoff(self, attempt: int) -> float:
        """确定性退避：2^attempt * base，加一个由 attempt 派生的固定抖动。"""
        jitter = (rng_for(attempt, "backoff").random() * 0.5) + 0.75
        return min(self.retry_base * (2**attempt) * jitter, 60.0)

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        oracle: str | None = None,
        marker: str = "SIG",
        schema: dict | None = None,
    ) -> Reply:
        """schema 非空 ⇒ 强制 tool_use 结构化输出：解析失败这一类污染从源头消失。

        返回值仍渲染成 `SIG: ...` / `STATE:\n...` 的文本，判分层无需改动。
        """
        del oracle  # 真实模型看不到真值
        sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tokens,
            temperature=self.temperature,
            messages=turns,
        )
        if sys_txt:
            kwargs["system"] = sys_txt
        if schema is not None:
            kwargs["tools"] = [
                {"name": "report_state", "description": "汇报执行后的状态", "input_schema": schema}
            ]
            kwargs["tool_choice"] = {"type": "tool", "name": "report_state"}

        t0 = time.perf_counter()
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                kw = dict(kwargs)
                if self._thinking_ok:
                    kw["extra_body"] = {
                        "thinking": {"type": "enabled" if (self.b or 0) > 0 else "disabled"}
                    }
                # 大 max_tokens（thinking 臂必需）下 SDK 强制流式，统一走 stream
                with self.cli.messages.stream(**kw) as st:
                    r = st.get_final_message()
                break
            except Exception as e:  # noqa: BLE001
                st = self._status(e)
                if self._thinking_ok and st == 400:
                    self._thinking_ok = False  # 端点不接受 thinking 参数：降级重试
                    self.warnings.append("thinking 参数被拒，已降级为默认模式")
                    continue
                last = e
                if st in self.RETRY_STATUS and attempt < self.max_retries:
                    time.sleep(self._backoff(attempt))
                    continue
                raise
        else:  # pragma: no cover
            raise last  # type: ignore[misc]

        ms = (time.perf_counter() - t0) * 1000
        text = "".join(
            b.text for b in r.content if getattr(b, "type", "") == "text" and hasattr(b, "text")
        )
        if schema is not None:  # 结构化：从 tool_use 取，渲染成判分层认识的格式
            for b in r.content:
                if getattr(b, "type", "") == "tool_use":
                    inp = b.input or {}
                    if "sig" in inp:
                        text = "SIG: " + " ".join(str(int(x)) for x in inp["sig"])
                    elif "state" in inp:
                        text = "STATE:\n" + str(inp["state"])
                    break
        think = "".join(
            getattr(b, "thinking", "") for b in r.content if getattr(b, "type", "") == "thinking"
        )
        u = r.usage
        out_tok = int(getattr(u, "output_tokens", 0) or 0)
        # Anthropic 口径把思考计入 output_tokens；按文本比例拆分只为报表可读
        think_tok = ntok(think) if think else 0
        return Reply(
            text,
            Usage(
                int(getattr(u, "input_tokens", 0) or 0),
                max(out_tok - think_tok, 0),
                think_tok,
                ms,
                1,
            ),
            stop_reason=getattr(r, "stop_reason", None),
            reasoning=think or None,
        )


class MockClient:
    """合成模型：以概率 (1-p) 注入一个**判分可见**的错误。用于验证流水线与拟合器。

    注入必须在判分通道里可见，否则合成自检本身有偏。早先的实现是在渲染文本上做
    字符级手术，漏洞是域相关的：扫雷每行是无空格串 `??3?`，翻转表把 `?` 映射回
    `?`（恒等），于是标称 p=0.80 实测 p̂=0.975——**87% 的注入是空操作**，s5perm 偏
    +0.076。现在改为对**状态结构**做扰动（复用闸门 h 的扰动族），并逐个候选校验
    "扰动后在当前通道上确实判错"，做不到就换一个候选。
    """

    model = "mock"

    def __init__(self, p_step: float = 0.9, seed: int = 0, tag: str = ""):
        # tag 必须随 (实例, 臂, 重复) 变化，否则所有 run 共用同一条随机流
        self.p, self.seed, self.tag, self.i = p_step, seed, tag, 0
        self._sys = self._truth = None
        self._channel = "snapshot"
        self.invisible_fallbacks = 0  # 结构扰动全都不可见时的兜底次数（应为 0）

    def set_truth(self, system, state, channel: str) -> None:
        """runner 每步调用（只有 mock 实现）：把结构化真值交给合成模型。"""
        self._sys, self._truth, self._channel = system, state, channel

    def _structural_error(self, rng) -> str | None:
        """返回一个在当前通道上必定判错的回复正文；找不到则 None。"""
        from task_generator.core.perturb import FAMILIES
        from task_generator.core.util import canon, gradable_of

        sysm, truth = self._sys, self._truth
        if sysm is None or truth is None:
            return None
        base = canon(gradable_of(sysm, truth))
        names = sorted(FAMILIES)
        for _ in range(40):
            # 扰动后的状态可能非法（s5perm 的置换值越界等），域的 render/signature
            # 会直接抛异常。这个异常若逸出，run_instance 会把它当致命错误并**截断整条
            # run**——实测让 s5perm 少了 127/1440 步并带来 +0.03 的偏差。一律换候选。
            try:
                bad = FAMILIES[rng.choice(names)](truth, rng)
                if bad is None or canon(gradable_of(sysm, bad)) == base:
                    continue
                if self._channel == "signature":
                    if sysm.signature(bad) == sysm.signature(truth):
                        continue  # 该通道对此扰动盲：换一个候选
                    return " ".join(str(x) for x in sysm.signature(bad))
                text = sysm.render(bad)
                parsed = sysm.parse_state(text)  # 必须仍可解析，否则注入的是格式失败
            except Exception:  # noqa: BLE001
                continue
            if parsed is None or canon(gradable_of(sysm, parsed)) == base:
                continue
            return text
        return None

    @staticmethod
    def _text_surgery(text: str, rng) -> str:
        """兜底：旧的字符级手术。可能不可见，所以只在结构扰动失败时使用。"""
        lines = text.split("\n")
        li = rng.randrange(len(lines) - 1, len(lines)) if len(lines) == 1 else rng.randrange(1, len(lines))
        toks = lines[li].split()
        if not toks:
            return text
        j = rng.randrange(len(toks))
        try:
            toks[j] = str(int(toks[j]) + rng.choice([-1, 1]))
        except ValueError:  # 非数字：翻一个字符（棋盘/网格类）
            t = toks[j]
            c = rng.randrange(len(t))
            flip = {".": "#", "#": ".", "X": "O", "O": "X"}.get(t[c], "?")
            toks[j] = t[:c] + flip + t[c + 1 :]
        lines[li] = " ".join(toks)
        return "\n".join(lines)

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        oracle: str | None = None,
        marker: str = "SIG",
        schema: dict | None = None,
    ) -> Reply:
        del schema
        self.i += 1
        truth = oracle or ""  # 仅 mock 可见的真值
        rng = rng_for(self.seed, "mock", self.tag, str(self.i))
        body = truth
        if rng.random() > self.p and truth:
            bad = self._structural_error(rng)
            if bad is not None:
                body = bad
            else:
                self.invisible_fallbacks += 1
                body = self._text_surgery(truth, rng)
        text = (f"{marker}: " + body) if marker == "SIG" else (f"{marker}:\n" + body)
        pt = sum(ntok(str(m.get("content", ""))) for m in messages)
        return Reply(text, Usage(pt, ntok(text), 0, 1.0, 1))


class OAIClient:
    """OpenAI 兼容端点（tu-zi 聚合器等）。用于跨模型区分度对比。

    与 GLMClient 相同的重试/退避口径；usage 里的 reasoning_tokens 单独记账，
    这样"模型"与"思考量"这两个自变量不会在事后被混在一起。
    """

    RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504, 529)

    def __init__(
        self,
        model: str,
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 900.0,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        from openai import OpenAI

        key = api_key or os.environ.get("TUZI_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("缺少 TUZI_KEY / OPENAI_API_KEY")
        base = base_url or os.environ.get("TUZI_BASE_URL", "https://api.tu-zi.com/v1")
        self.cli = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=timeout_s)
        self.model, self.b, self.temperature = model, thinking_budget, temperature
        self.max_retries, self.retry_base = max_retries, retry_base_seconds
        self.warnings: list[str] = []
        self._no_temp = False  # 部分推理模型不接受 temperature
        self._mct = False  # 部分推理模型只接受 max_completion_tokens（如 gpt-6.1-sol）
        self.extra_body: dict = {}  # 子类追加的端点专用参数
        self.served_models: set[str] = set()  # API 回报的实际模型版本
        self.stream = False  # 长推理步需要流式，否则网关/端点会按空闲超时断开

    @staticmethod
    def _effort(level: int) -> str:
        return {0: "minimal", 1: "low", 2: "medium", 3: "high", 4: "max", 5: "xhigh"}.get(level, "high")

    def _reasoning_params(self, level: int) -> dict:
        """推理强度在请求体里的写法；个别端点（网关上的 Gemini）要换成原生参数。"""
        return {"reasoning_effort": self._effort(level)}

    def _create(self, kw: dict):
        """发一次请求，返回 (completion, 响应头)。

        流式时拼回一个与非流式同形的 completion。2026-10-29 实测：deepseek-v4-pro 在
        high 推理下单步 318 秒，非流式请求在网关层 504 超时（重试 5 次全失败）；流式时
        连接一直有数据，不会被当成空闲断开。
        """
        if not self.stream:
            return self.cli.chat.completions.create(**kw), None
        from types import SimpleNamespace

        kw = dict(kw, stream=True, stream_options={"include_usage": True})
        raw = self.cli.chat.completions.with_raw_response.create(**kw)
        content: list[str] = []
        reasoning_parts: list[str] = []
        tool_args: list[str] = []
        sigs: list = []
        finish, usage, served = None, None, None
        for ch in raw.parse():
            served = getattr(ch, "model", None) or served
            if getattr(ch, "usage", None) is not None:
                usage = ch.usage
            if not ch.choices:
                continue
            c0 = ch.choices[0]
            if c0.finish_reason:
                finish = c0.finish_reason
            delta = c0.delta
            if getattr(delta, "content", None):
                content.append(delta.content)
            d_extra = getattr(delta, "model_extra", None) or {}
            rc = getattr(delta, "reasoning_content", None) or d_extra.get("reasoning_content")
            if rc:
                reasoning_parts.append(str(rc))
            psf = d_extra.get("provider_specific_fields") or {}
            sigs.extend(psf.get("thought_signatures") or [])
            for tc in getattr(delta, "tool_calls", None) or []:
                fn = getattr(tc, "function", None)
                if fn is not None and getattr(fn, "arguments", None):
                    tool_args.append(fn.arguments)
        if usage is None:
            # 流里没有 usage 块：记成 0 并留警告，不能当成没花钱而不声张
            self.warnings.append("流式响应缺 usage，本次 token/费用记为 0")
            usage = SimpleNamespace(prompt_tokens=0, completion_tokens=0)
        tool_calls = (
            [SimpleNamespace(function=SimpleNamespace(arguments="".join(tool_args)))]
            if tool_args else None
        )
        msg = SimpleNamespace(
            content="".join(content),
            tool_calls=tool_calls,
            reasoning_content="".join(reasoning_parts) or None,
            provider_specific_fields={"thought_signatures": sigs} if sigs else None,
        )
        r = SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason=finish)], usage=usage, model=served
        )
        return r, raw.headers

    @staticmethod
    def _transient(exc: Exception) -> bool:
        """连接断开 / 读超时 / 流中断：没有 HTTP 状态码，但同样该重试。"""
        import openai

        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return True
        # 流读到一半上游断开时，SDK 抛的是不带状态码的 APIError，原因只在消息里
        # （2026-11-01：Vertex 'Connection closed' / 'Connection reset by peer'，三条轨迹因此中止）
        msg = str(exc)
        return (
            isinstance(exc, openai.APIError)
            and getattr(exc, "status_code", None) is None
            and any(k in msg for k in ("APIConnectionError", "Connection closed", "Connection reset",
                                       "TransferEncodingError"))
        )

    @staticmethod
    def _status(exc: Exception) -> int | None:
        for obj in (exc, getattr(exc, "response", None)):
            c = getattr(obj, "status_code", None) or getattr(obj, "status", None)
            if isinstance(c, int):
                return c
        return None

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        oracle: str | None = None,
        marker: str = "SIG",
        schema: dict | None = None,
    ) -> Reply:
        del oracle, marker
        msgs = [
            {"role": m["role"], "content": m["content"],
             **({"provider_specific_fields": m["provider_specific_fields"]}
                if m.get("provider_specific_fields") else {})}
            for m in messages
        ]
        t0 = time.perf_counter()
        last: Exception | None = None
        attempt = 0
        while attempt <= self.max_retries:
            kw: dict = {"model": self.model, "messages": msgs}
            kw["max_completion_tokens" if self._mct else "max_tokens"] = max_tokens
            if not self._no_temp:
                kw["temperature"] = self.temperature
            eb = dict(self.extra_body)
            if self.b is not None:
                # 串行预算必须显式控制：同一模型默认模式可能 0 reasoning token，
                # 与另一模型的高 effort 相比就不是"模型差异"而是"预算差异"。
                eb.update(self._reasoning_params(int(self.b)))
            if eb:
                kw["extra_body"] = eb
            if schema is not None:
                kw["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": "report_state",
                            "description": "汇报执行后的状态",
                            "parameters": schema,
                        },
                    }
                ]
                kw["tool_choice"] = {"type": "function", "function": {"name": "report_state"}}
            try:
                r, headers = self._create(kw)
                break
            except Exception as e:  # noqa: BLE001
                last = e
                st, msg = self._status(e), str(e)
                # 参数不被接受时的降级**不消耗重试次数**，否则会把 attempt 用光后
                # 带着未绑定的 r 掉出循环（曾表现为 UnboundLocalError 掩盖真实错误）
                if st == 400 and "reasoning_effort" in msg and self.b is not None:
                    self.b = None  # 端点不接受 effort：降级并记录，不静默混淆
                    self.warnings.append("该模型不接受 reasoning_effort，已去掉")
                    continue
                if st == 400 and "max_completion_tokens" in msg and not self._mct:
                    # 同一个上限换参数名，不改数值；放在 temperature 分支之前，
                    # 因为这条报错里也含 "max_tokens"，会被下面误判成温度问题。
                    self._mct = True
                    self.warnings.append("该模型要求 max_completion_tokens，已改用")
                    continue
                if st == 400 and ("temperature" in msg or "max_tokens" in msg) and not self._no_temp:
                    self._no_temp = True
                    self.warnings.append("该模型不接受 temperature，已去掉")
                    continue
                if (st in self.RETRY_STATUS or self._transient(e)) and attempt < self.max_retries:
                    time.sleep(min(self.retry_base * (2**attempt), 45.0))
                    attempt += 1
                    continue
                raise
        else:
            raise last if last else RuntimeError("重试次数耗尽且无异常记录")
        ms = (time.perf_counter() - t0) * 1000
        ch = r.choices[0].message
        text = ch.content or ""
        if schema is not None and getattr(ch, "tool_calls", None):
            import json as _json

            try:
                inp = _json.loads(ch.tool_calls[0].function.arguments or "{}")
                if "sig" in inp:
                    text = "SIG: " + " ".join(str(int(x)) for x in inp["sig"])
                elif "state" in inp:
                    text = "STATE:\n" + str(inp["state"])
            except Exception:  # noqa: BLE001
                pass
        reasoning_text = (
            getattr(ch, "reasoning_content", None)
            or (getattr(ch, "model_extra", None) or {}).get("reasoning_content")
            or None
        )
        if not text:
            text = reasoning_text or ""
        u = r.usage
        det = getattr(u, "completion_tokens_details", None)
        # OpenAI exposes this inside completion_tokens_details; several local
        # compatibility proxies expose the same count directly on usage.
        reasoning = int(
            (getattr(det, "reasoning_tokens", 0) if det else 0)
            or getattr(u, "reasoning_tokens", 0)
            or 0
        )
        pdet = getattr(u, "prompt_tokens_details", None)
        cached = int((getattr(pdet, "cached_tokens", 0) if pdet else 0) or 0)
        # DeepSeek 官方端点把缓存命中报在 usage.prompt_cache_hit_tokens，prompt_tokens_details 里是 0
        cached = cached or int(getattr(u, "prompt_cache_hit_tokens", 0) or 0)
        cost = float(getattr(u, "cost", 0.0) or 0.0)
        if not cost and headers is not None:
            try:
                cost = float(headers.get("x-litellm-response-cost") or 0.0)
            except ValueError:
                cost = 0.0
        if getattr(r, "model", None):
            self.served_models.add(str(r.model))
        psf = getattr(ch, "provider_specific_fields", None)
        if psf is None:
            psf = (getattr(ch, "model_extra", None) or {}).get("provider_specific_fields")
        meta = (
            {"provider_specific_fields": {"thought_signatures": psf["thought_signatures"]}}
            if psf and psf.get("thought_signatures") else None
        )
        if r.choices[0].finish_reason == "content_filter":
            # 2026-11-01 实测：claude-opus-5-5 对 s5perm 的 cascade 提示稳定拒答（0 输出 token）。
            # 判分层只看到空回复；这里记下来，输出失败才能把"拒答"和"格式错"分开报。
            self.warnings.append("模型拒答（finish_reason=content_filter）")
        return Reply(
            text,
            Usage(
                int(u.prompt_tokens or 0),
                max(int(u.completion_tokens or 0) - reasoning, 0),
                reasoning,
                ms,
                1,
                cached,
                cost,
            ),
            # Chat Completions 截断时报 "length"；协议层只认 "max_tokens"，
            # 不映射的话截断会被当成普通执行错误，budget_exhausted 永远是 0。
            stop_reason=(
                "max_tokens" if r.choices[0].finish_reason == "length" else r.choices[0].finish_reason
            ),
            meta=meta,
            reasoning=reasoning_text,
        )


class LocalChatClient(OAIClient):
    """Keyless client for the workspace-local Chat Completions proxy.

    Keeping this endpoint separate from ``tuzi`` prevents an ambient API key or
    base-URL environment variable from silently changing an experiment route.
    The proxy ignores the dummy credential and owns upstream authentication.
    """

    BASE = "http://127.0.0.1:4242/v1"

    def __init__(
        self,
        model: str,
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 900.0,
    ):
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            timeout_s=timeout_s,
            api_key="local",
            base_url=self.BASE,
        )


class LiteLLMClient(OAIClient):
    """公司 LiteLLM 网关（OpenAI Chat Completions 兼容）。

    凭证读 `LITELLM_API_BASE` / `LITELLM_API_KEY`，没有则退回
    `LITELLM_PROD_API_BASE` / `LITELLM_PROD_API_KEY`（与 npc 数据链路的 .env 同名）。

    - 2026-10-29 实测：claude-opus-5-5 与 deepseek-v4-pro 不接受强制 tool_choice，
      所以跨厂商实验不要开 `--structured`，统一用文本协议。
    - Claude 的提示缓存要显式打 cache_control；全历史臂的提示只追加，
      在 system 与最后一条消息上打断点即可让下一步命中前缀。
    - 网关默认开着 redis 响应缓存：请求完全相同就直接回放旧回复（2026-10-30 实测，
      第二次 1 秒返回同一个 id，响应头带 x-litellm-cache-key）。同一实例的重复采样、
      以及前几步提示相同的 hist/win8 会因此变成同一条回复，所以每次请求都关掉。
    """

    def __init__(
        self,
        model: str,
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 900.0,
    ):
        base = os.environ.get("LITELLM_API_BASE") or os.environ.get("LITELLM_PROD_API_BASE")
        key = os.environ.get("LITELLM_API_KEY") or os.environ.get("LITELLM_PROD_API_KEY")
        if not base or not key:
            raise RuntimeError("缺少 LITELLM_API_BASE/LITELLM_API_KEY（或 LITELLM_PROD_*）")
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            timeout_s=timeout_s,
            api_key=key,
            base_url=base.rstrip("/") + "/v1",
        )
        self.stream = True
        self.extra_body["cache"] = {"no-cache": True}
        self._gemini = "gemini" in model.lower()
        self._base_v1 = base.rstrip("/") + "/v1"
        self._api_key = key
        self._timeout_s = timeout_s
        self._use_responses = model.lower().startswith(("gpt", "o1", "o3", "o4"))
        if self._use_responses:
            # 2026-12-09 实测（gpt-6.1-sol）：经网关走 /v1/chat/completions 时，reasoning_effort
            # 会被静默丢弃（传 minimal/high/max/bogus 全返回同样 ~270 tok 的默认推理量）；
            # 走 /v1/responses 传 reasoning={"effort": "max"} 才真正传到 Azure 并按档位生效。
            self._mct = True
        if "claude" in model.lower():
            self.extra_body["cache_control_injection_points"] = [
                {"location": "message", "role": "system"},
                {"location": "message", "index": -1},
            ]

    def _chat_responses(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        schema: dict | None = None,
        marker: str = "SIG",
    ) -> Reply:
        import httpx

        body: dict = {
            "model": self.model,
            "input": [{"role": m["role"], "content": str(m.get("content", ""))} for m in messages],
            "max_output_tokens": max_tokens,
            "store": False,
        }
        if self.b is not None:
            body["reasoning"] = {"effort": self._effort(int(self.b))}
        if schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "report_state",
                    "schema": schema,
                    "strict": True,
                }
            }
        headers_req = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        t0 = time.perf_counter()
        last: Exception | None = None
        resp_headers = None
        payload: dict = {}
        with httpx.Client(timeout=self._timeout_s, headers=headers_req) as cli:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = cli.post(f"{self._base_v1}/responses", json=body)
                    if resp.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                        time.sleep(min(self.retry_base * (2**attempt), 45.0))
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(
                            f"LiteLLM Responses HTTP {resp.status_code}: {resp.text[:1000]}"
                        )
                    payload = resp.json()
                    resp_headers = resp.headers
                    break
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    if isinstance(exc, RuntimeError) and str(exc).startswith("LiteLLM Responses HTTP"):
                        raise
                    if attempt < self.max_retries:
                        time.sleep(min(self.retry_base * (2**attempt), 45.0))
                        continue
                    raise
            else:
                raise last if last else RuntimeError("LiteLLM Responses retries exhausted")

        ms = (time.perf_counter() - t0) * 1000
        if resp_headers is not None and resp_headers.get("x-litellm-cache-key"):
            self.warnings.append("网关返回了缓存的回复（x-litellm-cache-key），本步不是新采样")
        text = AzureResponsesClient._output_text(payload)
        if schema is not None:
            text = AzureResponsesClient._render_structured(text, marker)
        usage = payload.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tot = int(usage.get("output_tokens") or 0)
        in_det = usage.get("input_tokens_details") or {}
        out_det = usage.get("output_tokens_details") or {}
        cached = int(in_det.get("cached_tokens") or 0)
        reasoning = int(out_det.get("reasoning_tokens") or 0)
        cost_hdr = resp_headers.get("x-litellm-response-cost") if resp_headers is not None else None
        cost = float(cost_hdr) if cost_hdr is not None else self._cost(
            payload.get("model") or self.model, in_tok, out_tot, cached
        )
        incomplete = payload.get("incomplete_details") or {}
        stop = incomplete.get("reason") if payload.get("status") == "incomplete" else None
        if stop == "max_output_tokens":
            stop = "max_tokens"
        return Reply(
            text=text,
            usage=Usage(
                in_tok,
                max(out_tot - reasoning, 0),
                reasoning,
                ms,
                1,
                cached,
                cost,
            ),
            stop_reason=stop or payload.get("status"),
        )

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4096,
        oracle: str | None = None,
        marker: str = "SIG",
        schema: dict | None = None,
    ) -> Reply:
        if self._use_responses:
            return self._chat_responses(messages, max_tokens=max_tokens, schema=schema, marker=marker)
        return super().chat(messages, max_tokens=max_tokens, oracle=oracle, marker=marker, schema=schema)

    def _reasoning_params(self, level: int) -> dict:
        if self._gemini:
            # thought signature 由 _create 收集、协议层随助手消息传回：2026-11-01 实测只传文本历史时
            # 16 步里 3 步 0 推理且全错，传回 signature 后 16/16 推理并答对（Google 对 Gemini 3+ 多轮的要求）。
            # 2026-11-01 实测（gemini-4-argon）：经网关传 reasoning_effort 时模型常常完全不推理
            # （s5perm cascade 6 次里 5 次 0 推理 token、同一个错答案）；传原生 thinkingConfig
            # 后 6/6 推理 1–1.5 万 token 并答对。2026-12-09 实测：Gemini 最高档是 HIGH，传 MAX 会静默关掉推理！
            lvl = self._effort(min(level, 3)).upper()
            return {"thinkingConfig": {"thinkingLevel": lvl, "includeThoughts": True}}
        return super()._reasoning_params(level)

    def _create(self, kw: dict):
        r, headers = super()._create(kw)
        if headers is not None and headers.get("x-litellm-cache-key"):
            self.warnings.append("网关返回了缓存的回复（x-litellm-cache-key），本步不是新采样")
        return r, headers


class ZhipuClient(OAIClient):
    """智谱官方 OpenAI 兼容端点（/api/paas/v4）。

    key 读 `GLM_API_KEY`（兼容 `ZHIPU_API_KEY`），base 默认 open.bigmodel.cn，可用
    `ZHIPU_API_BASE` 换成 api.z.ai。2026-10-30 实测（glm-5.3）：
    - 始终思考，不能关；`reasoning_effort` 只接受 low / high / max，不传时推理量最大；
    - 接受 temperature=0 和 max_tokens=131072；不传 high 时单步可达 2 分钟，所以走流式；
    - usage 报 reasoning_tokens 与 cached_tokens，不报费用 ⇒ 费用按 PRICES 价目表算。
    旧的 `GLMClient`（Anthropic 兼容端点）在 anthropic SDK 1.13 下因 temperature 参数报错。
    """

    BASE = "https://open.bigmodel.cn/api/paas/v4"

    def __init__(
        self,
        model: str = "glm-5.3",
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 1200.0,
    ):
        key = os.environ.get("GLM_API_KEY") or os.environ.get("ZHIPU_API_KEY")
        if not key:
            raise RuntimeError("缺少 GLM_API_KEY / ZHIPU_API_KEY")
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            timeout_s=timeout_s,
            api_key=key,
            base_url=os.environ.get("ZHIPU_API_BASE", self.BASE),
        )
        self.stream = True

    @staticmethod
    def _effort(level: int) -> str:
        # 不把 minimal/medium 悄悄换成相邻档：端点拒绝时报错，由调用方决定
        return {0: "minimal", 1: "low", 2: "medium", 3: "high", 4: "max"}.get(level, "high")


# DeepSeek 官方价目表（美元/百万 token：输入未命中, 输出, 输入命中），2026-11-02 查询
# api-docs.deepseek.com/quick_start/pricing。高峰价；非高峰为一半。
DEEPSEEK_PEAK_PRICES = {
    "deepseek-v4-pro": (1.32, 3.96, 0.044),
    "deepseek-flash": (0.30, 1.20, 0.006),
}


def deepseek_peak(ts: float) -> bool:
    """高峰时段：周一至周五 UTC 01:00–04:00 与 06:00–10:00（不含中国法定节假日，这里不处理节假日）。"""
    t = time.gmtime(ts)
    return t.tm_wday < 5 and (1 <= t.tm_hour < 4 or 6 <= t.tm_hour < 10)


class DeepSeekClient(OAIClient):
    """DeepSeek 官方 OpenAI 兼容端点（api.deepseek.com）。

    key 读 `DEEPSEEK_API_KEY`。2026-11-02 实测与官方文档：
    - 默认开思考、强度 high；`reasoning_effort` 接受 low / high / max；
    - 思考模式下 temperature 不报错但不生效；
    - 不带 tools 时，历史里的 reasoning_content 不用传回（传了也被忽略），所以只传正文；
    - usage 报 reasoning_tokens 与 prompt_cache_hit_tokens，不报费用 ⇒ 按请求时刻的
      高峰/非高峰价算，写进 cost_usd。
    经公司网关（腾讯云部署）调用同一模型时，多轮对话从第 3 步起大多只推理十几个 token
    （2026-11-01/02 实测），所以 DeepSeek 走官方端点。
    """

    BASE = "https://api.deepseek.com"

    def __init__(
        self,
        model: str = "deepseek-v4-pro",
        thinking_budget: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        timeout_s: float = 1800.0,
    ):
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY")
        super().__init__(
            model=model,
            thinking_budget=thinking_budget,
            temperature=temperature,
            max_retries=max_retries,
            retry_base_seconds=retry_base_seconds,
            timeout_s=timeout_s,
            api_key=key,
            base_url=os.environ.get("DEEPSEEK_API_BASE", self.BASE),
        )
        self.stream = True

    @staticmethod
    def _effort(level: int) -> str:
        return {0: "minimal", 1: "low", 2: "medium", 3: "high", 4: "max"}.get(level, "high")

    def chat(self, messages: list[dict], max_tokens: int = 4096, **kw) -> Reply:
        t0 = time.time()
        rp = super().chat(messages, max_tokens=max_tokens, **kw)
        u = rp.usage
        if not u.cost_usd and self.model in DEEPSEEK_PEAK_PRICES:
            pin, pout, pcache = DEEPSEEK_PEAK_PRICES[self.model]
            f = 1.0 if deepseek_peak(t0) else 0.5
            fresh = u.prompt_tok - u.cached_tok
            u.cost_usd = f * (fresh * pin + u.cached_tok * pcache
                              + (u.completion_tok + u.reasoning_tok) * pout) / 1e6
        return rp
