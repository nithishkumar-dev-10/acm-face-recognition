"""Local webcam tester for the enrolled student gallery."""
from collections import defaultdict
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from flask import Flask, abort, render_template, request

from prototype.demo import identify
from prototype.storage import key, open_gallery
from prototype.vision import Pipeline


def create_app():
    pipeline = Pipeline()
    gallery = open_gallery(Path("runtime/student-test.sqlite"), key(), "live-tester", pipeline.profile)
    lock = Lock()
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=512 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])

    @app.get("/")
    def index():
        return render_template("live.html", people=gallery[1])

    @app.post("/identify")
    def identify_frame():
        if request.mimetype != "image/jpeg":
            abort(415)
        data = request.get_data()
        if not data:
            abort(400)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            abort(400)
        with lock:
            try:
                person, outcome = identify(pipeline, image, gallery, defaultdict(list))
            finally:
                pipeline.times.clear()
        return {"person": person, "outcome": outcome}, {"Cache-Control": "no-store"}

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5051)
