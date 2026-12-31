"""
The interface: the generator makes a face, and the discriminator says if it is real or fake.

    python app.py

It opens a page in your browser. Everything runs on this computer, without the internet.
Close this window (or press Ctrl+C) to stop it.
"""

import argparse
import base64
import io
import json
import random
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from torchvision.transforms.functional import to_pil_image

import discriminate
from generate import load_generator, new_faces
from train import load_faces

PAGE = Path(__file__).parent / "interface.html"
PICTURES_PER_TEST = 20

generator = load_generator()
discriminator = discriminate.load_discriminator()
# Real photos that the model never trained on. They are not in the GitHub copy.
real_photos = load_faces(discriminate.TEST_FACES) if discriminate.TEST_FACES.exists() else None
one_at_a_time = threading.Lock()


def make_pictures(kind, count):
    if kind == "generated":
        return new_faces(generator, count)
    return real_photos[random.sample(range(len(real_photos)), count)]


def judge(kind, count):
    """Get pictures and let the discriminator judge them. It is never told what they are."""
    with one_at_a_time:
        pictures = make_pictures(kind, count)
        scores = discriminate.score(discriminator, pictures)
    answers = discriminate.says_real(scores)
    return [
        {
            "picture": to_data_url(picture),
            "score": round(value.item(), 4),
            "says": "real" if answer else "fake",
            "truth": "fake" if kind == "generated" else "real",
        }
        for picture, value, answer in zip(pictures, scores, answers)
    ]


def to_data_url(picture):
    file = io.BytesIO()
    to_pil_image((picture + 1) / 2).save(file, "PNG")
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def mixed_test():
    if real_photos is None:
        return judge("generated", PICTURES_PER_TEST)
    half = PICTURES_PER_TEST // 2
    pictures = judge("generated", half) + judge("real", half)
    random.shuffle(pictures)
    return pictures


def about():
    big_test = None
    if discriminate.SCORES_FILE.exists():
        scores = discriminate.read_scores()
        correct = discriminate.percent_correct(scores)
        big_test = {kind: {"count": len(scores[kind]), "correct": correct[kind]} for kind in scores}
    return {"cut_off": discriminate.CUT_OFF, "has_photos": real_photos is not None, "big_test": big_test}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        address = urlparse(self.path)
        kind = parse_qs(address.query).get("kind", [""])[0]
        if address.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif address.path == "/about":
            self.reply_json(about())
        elif address.path == "/one" and (kind == "generated" or kind == "real" and real_photos is not None):
            self.reply_json(judge(kind, 1)[0])
        elif address.path == "/test":
            self.reply_json(mixed_test())
        else:
            self.send_error(404)

    def reply_json(self, data):
        self.reply(json.dumps(data).encode(), "application/json")

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0, help="0 means any free port")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    link = f"http://127.0.0.1:{server.server_port}"
    print(f"Real or fake? is running at {link}\nClose this window to stop it.", flush=True)
    if not args.no_browser:
        webbrowser.open(link)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
