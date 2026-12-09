import re
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pytest
from cryptography.fernet import Fernet

from dashboard.app import create_app
from prototype.demo import identify
from prototype.evaluate import calibrate, outcomes
from prototype.protocol import make_manifest
from prototype.storage import connect, create_store, mark, open_gallery, slot
from prototype.vision import Unusable


def test_all_partitions_identity_image_and_role_disjoint(tmp_path):
    for i in range(21):
        d = tmp_path / f"p{i}"
        d.mkdir()
        for j in range(1 if i % 2 else 3):
            (d/f"{j}.jpg").write_bytes(f"{i}:{j}".encode())
    m = make_manifest(tmp_path, [1, 3], 2, 42)
    assert m == make_manifest(tmp_path, [1, 3], 2, 42)
    seen = set()
    for p in m["partitions"].values():
        known = {e["person"] for e in p["known"]}
        assert len(known) == 3 and len(p["unknown"]) == 2
        ids = known | set(p["unknown"])
        assert known.isdisjoint(p["unknown"]) and seen.isdisjoint(ids)
        seen |= ids
        for e in p["known"]:
            assert set([e["gallery"], *e["genuine"]]) == {
                f"{e['person']}/{i}.jpg" for i in range(3)}


def test_open_set_accounting_and_calibration():
    rows = [dict(known=k, person=p, top1=t, score=s) for k,p,t,s in [
        (True,"a","a",.8), (True,"b","a",.9), (True,"b",None,None),
        (True,"b","b",.3), (False,"c","a",.5), (False,"c",None,None)]]
    assert calibrate(rows) == .8
    m = outcomes(rows, .5)
    assert (m["known_wrong"], m["known_rejected"], m["correct_accepted"]) == (1,2,1)
    assert (m["rank1"], m["fnir"], m["fpir"], m["unknown_rejection_rate"]) == (.5,.75,.5,.5)
    for r in rows:
        if r["score"] is not None:
            r["score"] = .5
    assert calibrate(rows) > 1   # tied cost: prefer zero unknown accepts


@pytest.fixture
def store(tmp_path):
    path, cipher = tmp_path/"demo.sqlite", Fernet(Fernet.generate_key())
    cfg = {"manifest": "abc", "profile": {"model":"test"}, "threshold": .5, "size": 2,
           "frozen_digest": "abc", "rules": {"opens":"00:00", "closes":"00:00",
           "zone":"UTC", "grace_minutes":1440, "gate":"demo"}}
    v = np.ones(512, np.float32)/np.sqrt(np.float32(512))
    create_store(path, cfg, [("a",v), ("b",None)], cipher, "tester")
    return path, cipher, cfg, v


def test_immutable_encrypted_gallery_and_attendance(store):
    path, cipher, cfg, v = store
    assert v.tobytes() not in path.read_bytes()
    _, people, matrix = open_gallery(path, cipher, "tester", cfg["profile"])
    assert people == ["a"] and np.array_equal(v, matrix[0])
    with pytest.raises(ValueError, match="profile"):
        open_gallery(path, cipher, "tester", {})
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), connect(path) as db:
        db.execute("UPDATE anchors SET encrypted=X'00'")
    assert mark(path, "a", "face", "tester") == "on_time"
    assert mark(path, "a", "manual_id", "op", "ID checked") == "already_recorded"
    assert mark(path, "b", "manual_id", "op", "enrollment failed") == "on_time"
    with connect(path) as db:
        assert db.execute("SELECT count(*) FROM attendance").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM audit WHERE event='gallery_read'").fetchone()[0] == 1


def test_overnight_window_and_lateness():
    rules = dict(zone="UTC", opens="21:00", closes="02:00", grace_minutes=10)
    def at(d,h,m):
        return slot(rules,datetime(2026,3,d,h,m,tzinfo=timezone.utc))
    assert at(1,21,10) == ("2026-03-01","on_time")
    assert at(2,1,59) == ("2026-03-01","late")
    assert at(2,2,0) is None


def test_quality_failure_never_assigns_identity(store):
    class NoFace:
        def extract(self, img):
            raise Unusable("no_face")
    assert identify(NoFace(), None, (store[2], ["a"], np.array([store[3]])), {}) == (None, "no_face")


def test_admin_fallback_authentication_and_audit(store, tmp_path):
    app = create_app(store[0], tmp_path, password="demo-test")
    client = app.test_client()
    assert client.get("/").status_code == 401
    auth = ("operator", "demo-test")
    page = client.get("/", auth=auth)
    assert page.status_code == 200
    token = re.search(rb'name="csrf" value="([^"]+)"', page.data)[1].decode()
    form = {"person":"b","reason":"checked public demo ID","method":"manual_id"}
    assert client.post("/fallback", auth=auth, data=form).status_code == 403
    assert client.post("/fallback", auth=auth, data={**form,"csrf":token,"method":"face"}).status_code == 400
    assert client.post("/fallback", auth=auth, data={**form,"csrf":token}).status_code == 303
    with connect(store[0]) as db:
        assert db.execute("SELECT method FROM attendance WHERE person='b'").fetchone()[0] == "manual_id"
