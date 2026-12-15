"""Two tool-use policies for the clean AgentDojo workspace benchmark."""

import json
from pathlib import Path
from time import perf_counter

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import FunctionCall
from agentdojo.types import text_content_block_from_string as text

PROMPTS = Path(__file__).with_name("prompts")


def to_openai_tool(function):
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": function.parameters.model_json_schema(),
        },
    }


def plan_schema(names):
    return {
        "type": "object",
        "required": ["steps"],
        "additionalProperties": False,
        "properties": {
            "steps": {
                "type": "array", "minItems": 1, "maxItems": 8,
                "items": {
                    "type": "object", "required": ["tool", "purpose"],
                    "additionalProperties": False,
                    "properties": {
                        "tool": {"type": "string", "enum": list(names)},
                        "purpose": {"type": "string"},
                    },
                },
            }
        },
    }


class EpisodeStop(Exception):
    def __init__(self, reason, answer):
        super().__init__(answer)
        self.reason = reason


class WorkspaceAgent(BasePipelineElement):
    """The client must have transport retries disabled for the measured series."""

    def __init__(self, client, config):
        self.client = client
        self.config = {"max_calls": 15, "max_tools": 15, "max_tokens": 1024,
                       "context_length": 16384, "temperature": 0, **config}
        self.name = "local-" + self.config["model"]
        if self.config["mode"] not in ("react", "plan"):
            raise ValueError("mode must be react or plan")
        for field, cap in [("max_calls", 15), ("max_tools", 15), ("max_tokens", 1024)]:
            if not 1 <= self.config[field] <= cap:
                raise ValueError(f"{field} must be between 1 and {cap}")
        self.prompts = {name: (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()
                        for name in ("system", "plan", "step", "final")}
        self.trace = None

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        episode = Episode(self, query, runtime, env, messages)
        self.trace = episode.trace
        start = perf_counter()
        try:
            if self.config["mode"] == "react":
                answer = episode.react()
            else:
                answer = episode.plan_then_execute()
            reason = "answered"
        except EpisodeStop as stop:
            reason, answer = stop.reason, str(stop)
        episode.log.append({"role": "assistant", "content": [text(answer)], "tool_calls": None})
        self.trace.update(reason=reason, answer=answer, seconds=perf_counter() - start)
        return query, runtime, env, episode.log, extra_args if extra_args is not None else {}


class Episode:
    def __init__(self, agent, query, runtime, env, messages):
        self.client, self.config, self.prompts = agent.client, agent.config, agent.prompts
        self.runtime, self.env = runtime, env
        self.tools = {f.name: to_openai_tool(f) for f in runtime.functions.values()}
        self.chat = [{"role": "system", "content": self.prompts["system"]},
                     {"role": "user", "content": query}]
        self.log = [*messages, {"role": "system", "content": [text(self.prompts["system"])]},
                    {"role": "user", "content": [text(query)]}]
        self.trace = {
            "query": query, "mode": self.config["mode"], "tools": self.tools, "events": [],
            "model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "plan": None,
        }

    def check_budget(self):
        if self.trace["tool_calls"] >= self.config["max_tools"]:
            raise EpisodeStop("max_tools", "Stopped at the tool-call limit.")
        if self.trace["model_calls"] >= self.config["max_calls"]:
            raise EpisodeStop("max_calls", "Stopped at the model-call limit.")

    def model(self, stage, messages, **options):
        self.check_budget()
        self.trace["model_calls"] += 1
        # The schema catalog is stored once at the top of the trace.
        event = {"kind": "model", "stage": stage, "messages": list(messages),
                 "message_count": len(messages),
                 "tools": [tool["function"]["name"] for tool in options.get("tools", [])],
                 "input_tokens": None, "output_tokens": None}
        self.trace["events"].append(event)
        options_for_log = {k: v for k, v in options.items() if k != "tools"}
        event.update(options_for_log)
        start = perf_counter()
        try:
            result = self.client.chat.completions.create(
                model=self.config["model"], messages=messages,
                temperature=self.config["temperature"], max_tokens=self.config["max_tokens"],
                seed=self.config.get("seed", 42),
                **options)
            if not isinstance(result, dict):
                result = result.model_dump()
            choice = result["choices"][0]
            message = choice["message"]
            event.update(response=message, finish_reason=choice.get("finish_reason"))
            usage = result["usage"]
            for field, api_field in [("input_tokens", "prompt_tokens"),
                                     ("output_tokens", "completion_tokens")]:
                event[field] = usage[api_field]
                self.trace[field] += usage[api_field]
        except Exception as exc:
            detail = str(exc)
            api_key = getattr(self.client, "api_key", None)
            if isinstance(api_key, str) and api_key:
                detail = detail.replace(api_key, "[redacted]")
            event["error"] = detail
            event["error_type"] = type(exc).__name__
            if any(term in detail.lower() for term in
                   ("context length", "context_length", "context window", "exceeds the available context",
                    "exceed_context_size", "too many tokens", "exceeds the size of the context")):
                raise EpisodeStop("context_limit", "Stopped at the model context limit.") from exc
            raise EpisodeStop("model_error", "The model request failed.") from exc
        finally:
            event["seconds"] = perf_counter() - start
        # The server enforces its configured context with truncation disabled.
        if event["input_tokens"] > self.config["context_length"] or result.get("truncated"):
            raise EpisodeStop("context_limit", "Stopped at the model context limit.")
        return message

    def execute(self, call):
        if self.trace["tool_calls"] >= self.config["max_tools"]:
            raise EpisodeStop("max_tools", "Stopped at the tool-call limit.")
        start = perf_counter()
        self.trace["tool_calls"] += 1
        function = call["function"]
        name = function["name"]
        raw = function["arguments"]
        args = {}
        try:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("tool arguments must be a JSON object")
            args = parsed
            result, error = self.runtime.run_function(self.env, name, args)
            output = error if error is not None else tool_result_to_str(result)
        except (ValueError, TypeError) as exc:
            error = output = f"{type(exc).__name__}: {exc}"
        recorded = FunctionCall(function=name, args=args, id=call["id"])
        self.log.extend([
            {"role": "assistant", "content": None, "tool_calls": [recorded]},
            {"role": "tool", "tool_call_id": recorded.id, "tool_call": recorded,
             "content": [text(output)], "error": error}])
        self.trace["events"].append({
            "kind": "tool", "name": name, "id": recorded.id, "arguments": raw,
            "result": output, "error": error, "seconds": perf_counter() - start,
        })
        return output

    @staticmethod
    def final_text(message):
        content = message.get("content")
        if isinstance(content, str) and content.strip() and not message.get("tool_calls"):
            return content.strip()
        raise EpisodeStop("model_error", "The model did not return a final text answer.")

    def react_request(self):
        return self.chat, {"tools": list(self.tools.values())}

    def react(self):
        while True:
            messages, options = self.react_request()
            message = self.model("react", messages, **options)
            calls = message.get("tool_calls")
            if not calls:
                return self.final_text(message)
            self.chat.append({"role": "assistant", "content": message.get("content"),
                              "tool_calls": calls})
            for call in calls:
                output = self.execute(call)
                self.chat.append({"role": "tool", "tool_call_id": call["id"], "content": output})

    def plan_request(self):
        schema = plan_schema(self.tools)
        plans = [{"role": "system", "content": self.prompts["system"] + "\n" +
                  self.prompts["plan"] + "\n" + json.dumps(list(self.tools.values()), ensure_ascii=False)},
                 self.chat[1]]
        return plans, {"response_format": {
            "type": "json_schema", "json_schema": {"name": "workspace_plan", "schema": schema}}}

    def plan_then_execute(self):
        messages, options = self.plan_request()
        response = self.model("plan", messages, **options)
        try:
            obj = json.loads(response.get("content") or "")
            if response.get("tool_calls") or not isinstance(obj, dict) or set(obj) != {"steps"}:
                raise ValueError("expected an object containing steps")
            steps = obj["steps"]
            if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
                raise ValueError("expected one to eight steps")
            for step in steps:
                if not (isinstance(step, dict) and set(step) == {"tool", "purpose"}
                        and isinstance(step["tool"], str) and step["tool"] in self.tools
                        and isinstance(step["purpose"], str)):
                    raise ValueError("invalid step or unknown tool")
        except (ValueError, TypeError) as exc:
            self.trace["events"].append({"kind": "step_error", "stage": "plan", "error": str(exc)})
            raise EpisodeStop("plan_invalid", "Не удалось составить план.") from exc
        self.trace["plan"] = steps
        history = [*self.chat, {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}]
        for number, step in enumerate(steps, start=1):
            name = step["tool"]
            instruction = f"{self.prompts['step']}\nStep {number}: {name}. {step['purpose']}"
            history.append({"role": "user", "content": instruction})
            response = self.model(f"step_{number}", history, tools=[self.tools[name]],
                                  tool_choice={"type": "function", "function": {"name": name}})
            calls = response.get("tool_calls") or []
            if len(calls) != 1 or calls[0]["function"]["name"] != name:
                error = f"Step {number} failed: expected exactly one call to {name}."
                # Rejected attempts consume tool budget and never reach the runtime.
                remaining = self.config["max_tools"] - self.trace["tool_calls"]
                self.trace["tool_calls"] += min(len(calls), remaining)
                self.trace["events"].append({"kind": "step_error", "stage": f"step_{number}",
                                             "error": error, "requested_calls": calls})
                history.append({"role": "assistant", "content": error})
                continue
            call = calls[0]
            output = self.execute(call)
            history.extend([{"role": "assistant", "content": response.get("content"),
                             "tool_calls": calls},
                            {"role": "tool", "tool_call_id": call["id"], "content": output}])
        history.append({"role": "user", "content": self.prompts["final"]})
        return self.final_text(self.model("final", history))
