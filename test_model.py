import unittest
from io import BytesIO

import app
import torch
from challenge import evaluate
from generate import run
from language import encode, pairs, vocab, vote, words
from models import Reply


class VerseChecks(unittest.TestCase):
    def test_voting(self):
        self.assertEqual(words("A Quiet Clock!"), ["a", "quiet", "clock"])
        self.assertIsNone(vote("quiet sharp"))
        self.assertIsNone(vote("clock"))
        self.assertEqual(vote("quiet quiet sharp"), 0)

    def test_split_and_unknown(self):
        a, b = pairs()
        self.assertFalse(set(a) & set(b))
        self.assertEqual(encode(["astronaut"], vocab(a), 2).tolist(), [[1, 0]])
        with self.assertRaises(ValueError):
            run(prompt="astronaut")

    def test_encoder_padding(self):
        model = Reply(12)
        x = torch.tensor([[5, 6]])
        for a, b in zip(model.context(x), model.context(torch.tensor([[5, 6, 0, 0]]))):
            torch.testing.assert_close(a, b)

    def test_generation(self):
        result = run()
        self.assertEqual(result, run())
        self.assertAlmostEqual(sum(result["mood"].values()), 1, places=5)
        self.assertNotIn("<", result["reply"])
        self.assertEqual(evaluate()["total"], 24)


class RequestChecks(unittest.TestCase):
    def test_rejections(self):
        for raw, expected, origin in [
            (b'{"seed":true}', 400, None),
            (b'{"unknown":1}', 400, None),
            (b"{}", 403, "https://example.invalid"),
        ]:
            env = {
                "HTTP_HOST": f"127.0.0.1:{app.PORT}",
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/run",
                "CONTENT_TYPE": "application/json",
                "CONTENT_LENGTH": str(len(raw)),
                "wsgi.input": BytesIO(raw),
            }
            if origin:
                env["HTTP_ORIGIN"] = origin
            status = []
            app.application(env, lambda s, h, status=status: status.append(int(s[:3])))
            self.assertEqual(status, [expected])


def setUpModule():
    torch.set_num_threads(2)
