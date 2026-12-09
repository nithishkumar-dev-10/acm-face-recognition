"""Standalone webcam experiment. No attendance writes or liveness verdicts."""
import argparse
import secrets
from time import monotonic

import cv2
import numpy as np

from .vision import Pipeline, Unusable, align


def signals(gray, previous):
    """Aligned texture and inter-frame motion; neither proves a genuine presentation."""
    texture = cv2.Laplacian(gray, cv2.CV_64F).var()
    motion = None if previous is None else cv2.absdiff(gray, previous).mean()
    return texture, motion


class TurnChallenge:
    """Experimental secondary prompt: center -> random side -> center within 8s."""
    def __init__(self):
        self.direction = secrets.choice((-1, 1))
        self.stage = 0
        self.started = None

    def observe(self, points):
        eyes = points[:2]
        span = max(1., np.linalg.norm(eyes[1]-eyes[0]))
        offset = (points[2, 0] - eyes[:, 0].mean())/span
        if self.started is not None and monotonic()-self.started > 8:
            return "Timed out: verify ID manually"
        if self.stage == 0 and abs(offset) < .12:
            self.stage, self.started = 1, monotonic()
        elif self.stage == 1 and offset*self.direction > .24:
            self.stage = 2
        elif self.stage == 2 and abs(offset) < .12:
            self.stage = 3
        return ["Center face", "Turn nose toward screen "+("right" if self.direction > 0 else "left"),
                "Return to center", "Sequence observed: verify ID manually"][self.stage]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--challenge", action="store_true", help="opt-in secondary head-turn experiment")
    args = p.parse_args()
    pipeline, previous, challenge = Pipeline(), None, TurnChallenge()
    cap = cv2.VideoCapture(args.device)
    try:
        if not cap.isOpened():
            raise RuntimeError("No camera available")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")
            try:
                points = pipeline.detect(frame)
                gray = cv2.cvtColor(align(frame, points), cv2.COLOR_BGR2GRAY)
                texture, motion = signals(gray, previous)
                previous = gray
                label = f"Texture {texture:.1f}; motion {motion:.1f}" if motion is not None else "Starting"
                if args.challenge:
                    label += " | "+challenge.observe(points)
            except Unusable as e:
                previous, challenge, label = None, TurnChallenge(), str(e)
            cv2.putText(frame, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            cv2.imshow("Experimental signals only (q to quit)", frame)
            if cv2.waitKey(1) & 255 == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
