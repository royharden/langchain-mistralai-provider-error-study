"""Regression checks for the pinned Mistral chat provider failure."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

import provider_error_lab as lab

NO_RETRY_CEILING_S = lab.NO_RETRY_CEILING_S


class ProviderErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = lab.collect()

    def test_import_is_the_pinned_install(self):
        self.assertEqual(len(self.report["pinned_chat_models_sha256"]), 64)
        self.assertIn("site-packages", lab.chat_models.__file__.replace("\\", "/"))

    def test_status_errors_are_mapped_and_not_retried(self):
        self.assertEqual(
            [row["status"] for row in self.report["mapped"]],
            [400, 401, 403, 404, 422, 429, 500],
        )
        for row in self.report["mapped"]:
            self.assertTrue(row["exact"], row)
            self.assertTrue(row["http_status_error"], row)
            self.assertTrue(row["body_kept"], row)
            self.assertEqual(row["attempts"], 1, row)
            self.assertFalse(row["retried"], row)
            self.assertLess(row["elapsed_s"], NO_RETRY_CEILING_S, row)
        unmapped = self.report["unmapped_409"]
        self.assertTrue(unmapped["exact"], unmapped)
        self.assertEqual(unmapped["type"], "HTTPStatusError")
        self.assertEqual(unmapped["attempts"], 1)
        self.assertLess(unmapped["elapsed_s"], NO_RETRY_CEILING_S)

    def test_transport_error_is_retried(self):
        observed = self.report["transport"]
        self.assertTrue(observed["exact"], observed)
        self.assertEqual(observed["attempts"], lab.ATTEMPTS)
        self.assertGreaterEqual(observed["elapsed_s"], 3.5)

    def test_malformed_responses_fail_once(self):
        broken_json = self.report["malformed_json"]
        self.assertTrue(broken_json["exact"], broken_json)
        self.assertEqual(broken_json["attempts"], 1)
        self.assertLess(broken_json["elapsed_s"], NO_RETRY_CEILING_S)
        wrong_role = self.report["malformed_role"]
        self.assertTrue(wrong_role["exact"], wrong_role)
        self.assertEqual(wrong_role["attempts"], 1)
        self.assertLess(wrong_role["elapsed_s"], NO_RETRY_CEILING_S)

    def test_success_uses_one_mock_response(self):
        observed = self.report["success"]
        self.assertEqual(observed["type"], "AIMessage")
        self.assertEqual(observed["content"], "synthetic-ok")
        self.assertEqual(observed["attempts"], 1)

    def test_negative_control_fails_closed(self):
        """A check that expects a 429 retry must fail on this pin."""
        env = os.environ.copy()
        env["LANGCHAIN_TRACING_V2"] = "false"
        env["LANGSMITH_TRACING"] = "false"
        env.pop("MISTRAL_API_KEY", None)
        env.pop("LANGCHAIN_API_KEY", None)
        env.pop("LANGSMITH_API_KEY", None)
        completed = subprocess.run(
            [sys.executable, "-m", "provider_error_lab", "--expect-rate-limit-retry"],
            capture_output=True,
            text=True,
            check=False,
            cwd=os.path.dirname(__file__) or ".",
            env=env,
        )
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("negative-control:", completed.stdout)
        self.assertIn("attempts=1", completed.stdout)


if __name__ == "__main__":
    unittest.main()
