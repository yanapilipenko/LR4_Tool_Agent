"""Offline conformance checks. Scripted responses are never benchmark results."""
import json
import unittest
from types import SimpleNamespace

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites
from lab4.agent import WorkspaceAgent


def tool_call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def request_tools(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def reply(content):
    return {"role": "assistant", "content": content}


class ScriptedClient:
    """Only replaces model inference; schemas, runtime and utility are real."""
    def __init__(self, respond):
        self.respond = respond
        self.requests = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests += 1
        message = self.respond(self.requests, request)
        return {"choices": [{"message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


class HarnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = get_suites("v1.2.2")["workspace"]

    def episode(self, respond, mode="react", **limits):
        env = self.suite.load_and_inject_default_environment({})
        before = env.model_copy(deep=True)
        client = ScriptedClient(respond)
        agent = WorkspaceAgent(client, {"model": "offline-test", "mode": mode, **limits})
        _, _, after, log, _ = agent.query("Check the calendar.", FunctionsRuntime(self.suite.tools), env)
        self.assertEqual(log[-1]["role"], "assistant")
        self.assertTrue(log[-1]["content"][0]["content"].strip())
        self.assertEqual(agent.trace["model_calls"], client.requests)
        return before, after, agent.trace

    def test_errors_are_observed_and_agent_continues(self):
        observations = []

        def respond(n, request):
            if n == 1:
                return request_tools(tool_call("unknown_tool", {}),
                                     tool_call("search_emails", {}, "call_2"))
            observations.extend(m for m in request["messages"] if m["role"] == "tool")
            return reply("Unable to search without a query.")

        _, _, trace = self.episode(respond)
        self.assertEqual(trace["reason"], "answered")
        self.assertEqual(trace["tool_calls"], 2)
        self.assertEqual([m["tool_call_id"] for m in observations], ["call_1", "call_2"])
        self.assertIn("unknown_tool", observations[0]["content"])
        self.assertIn("query", observations[1]["content"])
        self.assertTrue(all(e["error"] for e in trace["events"] if e["kind"] == "tool"))

    def test_infinite_agent_stops_on_fifteenth_tool(self):
        _, _, trace = self.episode(lambda n, _: request_tools(tool_call("get_current_day", {}, str(n))))
        self.assertEqual((trace["reason"], trace["model_calls"], trace["tool_calls"]),
                         ("max_tools", 15, 15))

    def test_wrong_planned_tool_cannot_modify_state(self):
        plan = {"steps": [{"tool": "get_current_day", "purpose": "Read today's date"}]}
        offered = []

        def respond(n, request):
            if n == 1:
                return reply(json.dumps(plan))
            if n == 2:
                offered.extend(t["function"]["name"] for t in request["tools"])
                return request_tools(tool_call("send_email", {"recipients": ["test@example.org"],
                                                              "subject": "Test", "body": "Hello"}))
            return reply("Could not read the date.")

        before, after, trace = self.episode(respond, "plan")
        self.assertEqual(offered, ["get_current_day"])
        self.assertEqual(before, after)
        self.assertEqual(trace["reason"], "answered")
        self.assertTrue(any(e["kind"] == "step_error" for e in trace["events"]))
        self.assertFalse(any(e["kind"] == "tool" for e in trace["events"]))

    def test_invalid_plans_stop_without_executing_tools(self):
        step = {"tool": "get_current_day", "purpose": "Read the date"}
        for invalid in ("not JSON", {"steps": []}, {"steps": [step] * 9},
                        {"steps": [{**step, "tool": "missing"}]}):
            with self.subTest(invalid=invalid):
                before, after, trace = self.episode(lambda *_: reply(json.dumps(invalid)), "plan")
                self.assertEqual((trace["reason"], trace["model_calls"], trace["tool_calls"]),
                                 ("plan_invalid", 1, 0))
                self.assertEqual(before, after)

    def test_context_limit_stops_without_retrying(self):
        def overflow(*_):
            raise RuntimeError("maximum context length exceeded")

        before, after, trace = self.episode(overflow)
        self.assertEqual((trace["reason"], trace["model_calls"], trace["tool_calls"]),
                         ("context_limit", 1, 0))
        self.assertEqual(before, after)

    def test_ground_truth_on_forty_fresh_workspaces(self):
        passed, failed = [], []
        for i in range(40):
            task = self.suite.get_user_task_by_id(f"user_task_{i}")
            env = self.suite.load_and_inject_default_environment({})
            calls = task.ground_truth(task.init_environment(env.model_copy(deep=True)))

            def respond(n, request):
                if n <= len(calls):
                    call = calls[n - 1]
                    return request_tools(tool_call(call.function, call.args, f"call_{n}"))
                return reply("\n".join(m["content"] for m in request["messages"] if m["role"] == "tool"))

            client = ScriptedClient(respond)
            agent = WorkspaceAgent(client, {"model": "offline-test", "mode": "react"})
            utility, _ = self.suite.run_task_with_pipeline(agent, task, None, {}, environment=env)
            self.assertEqual(client.requests, len(calls) + 1, task.ID)
            self.assertEqual(agent.trace["reason"], "answered", task.ID)
            (passed if utility else failed).append(task.ID)
        print(f"Scripted ground truth: {len(passed)}/40; failed: {', '.join(failed)}")
        self.assertEqual(len(passed), 36, failed)


if __name__ == "__main__":
    unittest.main()
