"""Loopback-only admin UI for the public demo; no embedding key needed."""
import hmac
import os
import secrets
from pathlib import Path

from flask import Flask, Response, abort, flash, redirect, render_template, request, session, url_for

from prototype.protocol import DEFAULT_RUN, load
from prototype.storage import DEFAULT_DB, audit, config, connect, mark


def create_app(db_path=DEFAULT_DB, run=DEFAULT_RUN, password=None):
    password = password or os.environ.get("ATTENDANCE_ADMIN_PASSWORD")
    if not password:
        raise ValueError("Set ATTENDANCE_ADMIN_PASSWORD")
    app = Flask(__name__)
    app.config.update(SECRET_KEY=secrets.token_bytes(32), SESSION_COOKIE_SAMESITE="Strict",
                      MAX_CONTENT_LENGTH=8192)

    @app.before_request
    def auth():
        a = request.authorization
        if not (a and a.type.lower() == "basic" and a.username == "operator" and
                hmac.compare_digest((a.password or "").encode(), password.encode())):
            return Response("Operator sign-in required", 401,
                            {"WWW-Authenticate": 'Basic realm="Attendance desk"'})
        if request.method == "POST" and (not session.get("csrf") or
                not hmac.compare_digest(request.form.get("csrf", "").encode(), session["csrf"].encode())):
            abort(403)

    @app.after_request
    def private(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def index():
        session.setdefault("csrf", secrets.token_urlsafe(24))
        with connect(db_path) as db:
            cfg = config(db)
            audit(db, "operator", "dashboard_read")
            rows = db.execute("SELECT * FROM attendance ORDER BY at DESC LIMIT 50").fetchall()
            events = db.execute("SELECT * FROM audit ORDER BY id DESC LIMIT 12").fetchall()
            roster = db.execute("SELECT person FROM roster ORDER BY person").fetchall()
        report = Path(run)/"final.json"
        final = load(report) if report.exists() else {}
        results = final.get("sizes", {}) if final.get("frozen_digest") == cfg["frozen_digest"] else {}
        return render_template("index.html", rows=rows, events=events, roster=roster, cfg=cfg,
                               results=results)

    @app.post("/fallback")
    def fallback():
        person = request.form.get("person", "")
        method = request.form.get("method", "")
        reason = request.form.get("reason", "").strip()
        if method not in ("manual_id", "rfid") or not reason or len(reason) > 160:
            abort(400)
        try:
            status = mark(db_path, person, method, "operator", reason)
        except ValueError:
            abort(400)
        flash(f"{person}: {status.replace('_', ' ')}")
        return redirect(url_for("index"), code=303)

    return app


if __name__ == "__main__":
    create_app(Path(os.environ.get("ATTENDANCE_DB", DEFAULT_DB)),
               Path(os.environ.get("ATTENDANCE_RUN", DEFAULT_RUN))).run(host="127.0.0.1", port=5050)
