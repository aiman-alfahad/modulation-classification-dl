import json
import os
import re
import shutil
import subprocess
import unittest

import numpy as np

from amc import extract_features
from amc.models import softmax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")


def embedded_model():
    html = open(os.path.join(DOCS, "index.html")).read()
    m = re.search(r"/\*MODEL_JSON_START\*/(.*?)/\*MODEL_JSON_END\*/", html, re.S)
    return json.loads(m.group(1))


class TestWebDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.load(open(os.path.join(DOCS, "reference_frames.json")))
        cls.model = embedded_model()

    def test_html_size(self):
        self.assertLess(os.path.getsize(os.path.join(DOCS, "index.html")), 300 * 1024)
        self.assertTrue(os.path.exists(os.path.join(DOCS, ".nojekyll")))

    def test_python_features_match_reference(self):
        # guards against the Python feature code drifting from what the demo was checked against
        for fr in self.ref["frames"]:
            z = (np.array(fr["re"]) + 1j * np.array(fr["im"]))[None, :]
            np.testing.assert_allclose(extract_features(z)[0], fr["features"], rtol=1e-9, atol=1e-12)

    def test_embedded_model_reproduces_reference_probs(self):
        d = self.model
        for fr in self.ref["frames"]:
            z = (np.array(fr["features"]) - np.array(d["mu"])) / np.array(d["sd"])
            p = softmax((z @ np.array(d["W"]) + np.array(d["b"]))[None, :])[0]
            np.testing.assert_allclose(p, fr["probs"], atol=1e-9)

    @unittest.skipIf(shutil.which("node") is None, "node not installed")
    def test_javascript_port_matches_python(self):
        r = subprocess.run(["node", os.path.join(ROOT, "tools", "check_web_demo.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
