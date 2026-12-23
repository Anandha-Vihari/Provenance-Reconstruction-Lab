import unittest
from unittest.mock import patch

from backend import api


class ApiRuntimeTests(unittest.TestCase):
    def test_health_degrades_when_v4_runtime_is_blocked(self):
        with patch.object(
            api,
            "_load_primary_model",
            side_effect=OSError("PyTorch runtime is blocked"),
        ):
            payload = api.health()

        self.assertEqual(payload["status"], "degraded")
        self.assertIsNone(payload["model"])
        self.assertEqual(
            payload["available_algorithms"],
            ["markov", "alignment", "graph", "hybrid"],
        )
        self.assertIn("blocked", payload["model_error"])


if __name__ == "__main__":
    unittest.main()
