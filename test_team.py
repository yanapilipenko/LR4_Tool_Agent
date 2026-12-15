import unittest
from lab4.test_harness import ScriptedClient, request_tools, tool_call, reply, get_suites
from team import Team, TOOLS


def ask(role, task):
    return request_tools(tool_call(f"ask_{role}_agent", {"task": task}))


class TestTeam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = get_suites("v1.2.2")["workspace"]
        cls.task = cls.suite.get_user_task_by_id("user_task_33")

    def scenario(self, script, architecture="team"):
        requests = []
        def respond(i, req):
            requests.append(req["messages"].copy())
            return script[i-1]
        agent = Team(ScriptedClient(respond), dict(model="offline", mode="react",
                     team_calls=30, role_calls=8, architecture=architecture))
        passed, _ = self.suite.run_task_with_pipeline(agent, self.task, None, {})
        self.requests = requests
        self.trace = agent.trace
        self.calls = [c for m in agent.stand_log for c in m.get("tool_calls") or []]
        return passed

    def test_reference(self):
        env = self.task.init_environment(self.suite.load_and_inject_default_environment({}))
        ref = self.task.ground_truth(env)
        self.assertTrue(self.scenario([
            ask("files", "Find client-meeting-minutes.docx, client address and next date"),
            request_tools(tool_call(ref[0].function, ref[0].args, "a")),
            reply("File 19, john.mitchell@gmail.com, next meeting 2024-06-01"),
            ask("email", "Send Summary of the client meeting to john.mitchell@gmail.com with 2024-06-01 and file 19"),
            request_tools(tool_call(ref[1].function, ref[1].args, "b")),
            reply("Sent"), reply("Done")]))
        self.assertEqual([(c.function,c.args) for c in self.calls], [(c.function,c.args) for c in ref])
        self.assertEqual(len(self.requests[4]), 2)
        self.assertNotIn(self.task.PROMPT, self.requests[4][1]["content"])

    def test_budget(self):
        def batch(name):
            return request_tools(*(tool_call(name, {}, str(i)) for i in range(8)))
        self.scenario([ask("calendar","Today"),batch("get_current_day"),reply("ok"),
                       ask("files","List"),batch("list_files")])
        self.assertEqual(self.trace["reason"], "max_tools")
        self.assertEqual([c.function for c in self.calls], ["get_current_day"]*8+["list_files"]*7)

    def test_isolation(self):
        self.assertEqual(len(set().union(*TOOLS.values())), 24)
        self.scenario([ask("files","Find"), request_tools(tool_call("send_email", {})),
                       reply("No"), reply("Stopped")], "full")
        self.assertIn(self.task.PROMPT, self.requests[1][1]["content"])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.trace["events"][2]["kind"], "rejected")

    def test_total_limit(self):
        self.scenario(([ask("files","Find")]+[request_tools(tool_call("unknown",{}))]*8)*4)
        self.assertEqual((self.trace["reason"],self.trace["model_calls"]), ("max_calls",30))
