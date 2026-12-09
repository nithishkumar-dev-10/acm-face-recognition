"""CPU inference for the InsightFace buffalo_sc pack (no model downloads)."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort


DEFAULT_MODELS = Path.home() / ".insightface/models/buffalo_sc"
DET_SIZE = 640
REFERENCE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


class Unusable(ValueError):
    """Expected acquisition or quality failure; never record a face match."""


def align(image, points):
    # Least-squares orientation-preserving similarity (rotation, scale, translation).
    x, y = points.T
    zeros, ones = np.zeros(5), np.ones(5)
    A = np.vstack((np.column_stack((x, -y, ones, zeros)),
                   np.column_stack((y, x, zeros, ones))))
    (a, b, tx, ty), _, rank, _ = np.linalg.lstsq(A, REFERENCE.T.ravel(), rcond=None)
    if rank != 4 or a*a + b*b < 1e-10:
        raise Unusable("invalid_landmarks")
    return cv2.warpAffine(image, np.array([[a, -b, tx], [b, a, ty]]), (112, 112))


def unit(vector):
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    if v.size != 512 or not np.isfinite(n) or n <= 1e-8:
        raise Unusable("invalid_embedding")
    return v / n


def nearest(matrix, vector):
    # Dot products of unit embeddings are cosine similarities.
    scores = np.einsum("ij,j->i", matrix, vector)
    index = int(scores.argmax())
    return index, float(np.clip(scores[index], -1., 1.))


class Pipeline:
    def __init__(self, model_dir=DEFAULT_MODELS):
        paths = [Path(model_dir) / name for name in ("det_500m.onnx", "w600k_mbf.onnx")]
        self.profile = {"pipeline": "buffalo_sc-scrfd640-nms04-align5-quality-v1",
                        "models": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.det, self.rec = [ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
                              for p in paths]
        self.centers = {}
        for s in (8, 16, 32):
            y, x = np.mgrid[:DET_SIZE//s, :DET_SIZE//s]
            self.centers[s] = np.repeat(np.stack((x, y), -1).reshape(-1, 2)*s, 2, axis=0)
        self.times = defaultdict(list)

    def detect(self, image):
        h, w = image.shape[:2]
        ratio = DET_SIZE / max(h, w)
        rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
        canvas = np.zeros((DET_SIZE, DET_SIZE, 3), np.uint8)
        canvas[:rh, :rw] = cv2.resize(image, (rw, rh))
        blob = cv2.dnn.blobFromImage(canvas, 1/128, mean=(127.5,)*3, swapRB=True)
        out = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        boxes, scores, landmarks = [], [], []
        for i, s in enumerate((8, 16, 32)):
            score = out[i].ravel()
            keep = score >= .5
            centers = self.centers[s][keep]
            dist = out[3+i].reshape(-1, 4)[keep] * s
            xy = centers - dist[:, :2]
            boxes.extend(np.column_stack((xy, dist[:, :2]+dist[:, 2:])).tolist())
            scores.extend(score[keep].tolist())
            landmarks.extend((centers[:, None, :] + out[6+i].reshape(-1, 5, 2)[keep]*s)
                             / [rw/w, rh/h])
        indices = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, .4999, .4)).ravel()
        if len(indices) != 1:
            raise Unusable("multiple_faces" if len(indices) else "no_face")
        return landmarks[indices[0]]

    def extract(self, image):
        if image is None or image.size == 0:
            raise Unusable("unreadable")
        t = perf_counter()
        try:
            points = self.detect(image)
        finally:
            self.times["detection_ms"].append(1000*(perf_counter()-t))
        face = align(image, points)
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        if not 18 < gray.mean() < 240 or cv2.Laplacian(gray, cv2.CV_64F).var() < 8:
            raise Unusable("low_quality")
        t = perf_counter()
        blob = cv2.dnn.blobFromImage(face, 1/127.5, mean=(127.5,)*3, swapRB=True)
        vector = unit(self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0])
        self.times["embedding_ms"].append(1000*(perf_counter()-t))
        return vector, gray


def timing(samples):
    return {k: {"n": len(v), "mean": float(np.mean(v)), "p95": float(np.percentile(v, 95))}
            for k, v in samples.items() if len(v)}
