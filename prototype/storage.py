"""Private, local SQLite store. Only the recognition process needs the Fernet key."""
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from cryptography.fernet import Fernet

DEFAULT_DB = Path("runtime/attendance.sqlite")

SCHEMA = """
CREATE TABLE settings (config TEXT NOT NULL);
CREATE TABLE roster (person TEXT PRIMARY KEY);
CREATE TABLE anchors (person TEXT PRIMARY KEY REFERENCES roster, encrypted BLOB NOT NULL);
CREATE TRIGGER no_anchor_update BEFORE UPDATE ON anchors BEGIN
 SELECT RAISE(ABORT, 'immutable anchor'); END;
CREATE TRIGGER no_anchor_delete BEFORE DELETE ON anchors BEGIN
 SELECT RAISE(ABORT, 'immutable anchor'); END;
CREATE TABLE attendance (
 day TEXT NOT NULL, gate TEXT NOT NULL, person TEXT NOT NULL REFERENCES roster,
 at TEXT NOT NULL, method TEXT NOT NULL, status TEXT NOT NULL,
 PRIMARY KEY(day, gate, person));
CREATE TABLE audit (
 id INTEGER PRIMARY KEY, at TEXT NOT NULL, actor TEXT NOT NULL, event TEXT NOT NULL,
 detail TEXT NOT NULL);
"""


def audit(db, actor, event, detail=""):
    db.execute("INSERT INTO audit(at,actor,event,detail) VALUES(?,?,?,?)",
               (datetime.now().astimezone().isoformat(), actor, event, detail))


@contextmanager
def connect(path):
    db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw", uri=True, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def key():
    value = os.environ.get("ATTENDANCE_KEY")
    if not value:
        raise ValueError("Set ATTENDANCE_KEY to the private Fernet key (see README)")
    return Fernet(value.encode())


def create_store(path, config, entries, cipher, actor):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        with connect(tmp) as db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO settings VALUES(?)", (json.dumps(config),))
            for person, vector in entries:
                db.execute("INSERT INTO roster VALUES(?)", (person,))
                if vector is not None:
                    anchor = np.asarray(vector, dtype="<f4")
                    if anchor.shape != (512,) or not np.isclose(np.linalg.norm(anchor), 1., atol=1e-5):
                        raise ValueError("Expected a unit-length 512-dimensional anchor")
                    payload = person.encode() + b"\0" + anchor.tobytes()
                    db.execute("INSERT INTO anchors VALUES(?,?)", (person, cipher.encrypt(payload)))
            audit(db, actor, "gallery_created", config["manifest"])
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def config(db):
    return json.loads(db.execute("SELECT config FROM settings").fetchone()[0])


def open_gallery(path, cipher, actor, profile):
    with connect(path) as db:
        cfg = config(db)
        if cfg["profile"] != profile:
            raise ValueError("Model or preprocessing differs from calibrated profile")
        people, vectors = [], []
        for row in db.execute("SELECT person,encrypted FROM anchors ORDER BY rowid"):
            person, raw = cipher.decrypt(row["encrypted"]).split(b"\0", 1)
            if person.decode() != row["person"]:
                raise ValueError("Anchor identity mismatch")
            people.append(row["person"])
            vectors.append(np.frombuffer(raw, dtype="<f4"))
        if not people:
            raise ValueError("No usable enrolled anchors")
        audit(db, actor, "gallery_read", str(len(people)))
    return cfg, people, np.stack(vectors)


def slot(rules, now):
    """Return gate business date and status; support overnight hours and DST."""
    local = now.astimezone(ZoneInfo(rules["zone"]))
    start, end = (time.fromisoformat(rules[k]) for k in ("opens", "closes"))
    clock = local.time()
    day = local.date()
    if start < end and not start <= clock < end:
        return None
    if start > end and end <= clock < start:
        return None
    if start >= end and clock < start:
        day -= timedelta(days=1)
    opening = datetime.combine(day, start, tzinfo=local.tzinfo)
    late = local.timestamp() - opening.timestamp() > rules["grace_minutes"]*60
    return day.isoformat(), "late" if late else "on_time"


def mark(path, person, method, actor, reason="", now=None):
    if method not in ("face", "manual_id", "rfid") or (method != "face" and not reason.strip()):
        raise ValueError("Fallback requires a verified ID and a reason")
    now = now or datetime.now().astimezone()
    with connect(path) as db:
        rules = config(db)["rules"]
        if not db.execute("SELECT 1 FROM roster WHERE person=?", (person,)).fetchone():
            raise ValueError("Identity is not in this roster")
        period = slot(rules, now)
        if not period:
            audit(db, actor, "outside_hours", person)
            return "outside_hours"
        day, status = period
        cur = db.execute("INSERT INTO attendance VALUES(?,?,?,?,?,?) "
                         "ON CONFLICT(day,gate,person) DO NOTHING",
                         (day, rules["gate"], person, now.isoformat(), method, status))
        result = status if cur.rowcount else "already_recorded"
        audit(db, actor, method+":"+result, (person+" "+reason).strip())
        return result
