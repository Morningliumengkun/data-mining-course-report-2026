"""Integration tests on train data, including a loopback Chat Completions server."""
import json
import os
import sqlite3
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from agent import answer, chat
from offline import simulate
from retrieval import DATA, ROOT, open_index
from tools_qa import CompanyTools, calculate


class MockAPI(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        message, _ = simulate(body["messages"], bool(body.get("tools")))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": message}],
                                     "usage": {"total_tokens": 10}}).encode())

    def log_message(self, *args):
        pass


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = open_index("structured")
        cls.db = sqlite3.connect((DATA / "finance.db").as_uri() + "?mode=ro", uri=True)
        cls.db.row_factory = sqlite3.Row
        cls.snow = CompanyTools(cls.db, cls.index, "1640147", "structured")

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        cls.index.close()

    def test_fiscal_years(self):
        tag = self.snow.find_metrics("revenue")[0]
        rows = self.snow.get_facts(tag, 3)
        self.assertEqual([r["id"] for r in rows], [2509712, 2509703, 2509691])
        growth = calculate("growth", rows[0]["fact_value"], rows[1]["fact_value"])
        self.assertAlmostEqual(growth["value"], 29.214688)
        self.assertIn("error", calculate("growth", 10, 0))

    def test_search(self):
        hits = self.snow.search_filing("Snowpark container services", 2025, "1")
        self.assertTrue(any("Snowpark" in r["text"] for r in hits))
        self.assertTrue(all(r["file"] == "snow-20250131.htm" and r["section"] == "1" for r in hits))
        now = CompanyTools(self.db, self.index, "1373715", "structured")
        self.assertTrue(now.search_filing("subscriptions", 2024, "7"))

    def test_enhanced_deferred_revenue(self):
        # The ServiceNow example in the report uses the same index as Structured.
        plain = CompanyTools(self.db, self.index, "1373715", "structured")
        enhanced = CompanyTools(self.db, self.index, "1373715", "enhanced")
        query = "contract assets contract liabilities deferred revenue"
        old = plain.search_filing(query, 2024)
        new = enhanced.search_filing(query, 2024)
        self.assertEqual(old[:4], new[:4])
        self.assertEqual(len(new), 5)
        self.assertEqual((new[-1]["chunk"], new[-1]["neighbor_of"]), (1017, 1016))
        self.assertEqual(new[-1]["section"], new[0]["section"])
        self.assertEqual(new[-1]["file"], new[0]["file"])
        tags = enhanced.find_metrics("deferred revenue")
        self.assertEqual(tags[:2], ["ContractWithCustomerLiabilityCurrent",
                                    "ContractWithCustomerLiabilityNoncurrent"])
        self.assertNotIn("DeferredRevenueCurrent", tags)
        self.assertTrue(all(enhanced.get_facts(tag) for tag in tags))

    def test_chat_http_roundtrip(self):
        env = dict(LLM_MODEL="simulation", LLM_API_KEY="", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
        questions = json.loads((ROOT / "train/questions.json").read_text(encoding="utf-8"))
        with HTTPServer(("127.0.0.1", 0), MockAPI) as server:
            server.requests = []
            env["LLM_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, env):
                    text, calls, usage, error = answer(questions[4]["question"], self.snow, chat)
            finally:
                server.shutdown()
                thread.join()
        self.assertIsNone(error)
        self.assertIn("29.21%", text)
        self.assertEqual([c["tool"] for c in calls],
                         ["find_metrics", "get_facts", "calculate", "search_filing"])
        self.assertEqual(sum(x["total_tokens"] for x in usage), 50)
        self.assertEqual(len(server.requests), 5)
        self.assertTrue(all(path == "/v1/chat/completions" for path, _ in server.requests))
        last = server.requests[-1][1]["messages"]
        for request, reply in zip(last[2::2], last[3::2]):
            self.assertEqual(request["tool_calls"][0]["id"], reply["tool_call_id"])


if __name__ == "__main__":
    unittest.main()
