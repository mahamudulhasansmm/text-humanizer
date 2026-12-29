"""Flask web app: python app.py, then open http://127.0.0.1:5000"""
import csv
import io
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request

from core.pipeline import humanize
from core.rewriter import TONES

app = Flask(__name__)
RUNS = Path(__file__).parent / "runs"
DETECTORS = ["Turnitin", "QuillBot", "ZeroGPT", "Copyleaks"]
MAX_WORDS = 3000


def load_runs():
    return sorted((json.loads(f.read_text(encoding="utf-8")) for f in RUNS.glob("*.json")),
                  key=lambda r: r["time"], reverse=True)


@app.get("/")
def home():
    return render_template("index.html", detectors=DETECTORS, tones=TONES)


@app.post("/api/humanize")
def api_humanize():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))
    if len(text.split()) > MAX_WORDS:
        return jsonify(error=f"Please keep the text under {MAX_WORDS} words."), 400
    if data.get("tone", "neutral") not in TONES:
        return jsonify(error="Unknown tone."), 400
    try:
        result = humanize(text, data.get("tone", "neutral"), bool(data.get("restructure", True)))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    result["id"] = uuid.uuid4().hex[:12]
    RUNS.mkdir(exist_ok=True)
    record = {"id": result["id"], "time": datetime.now().isoformat(timespec="seconds"),
              "title": " ".join(result["original"].split()[:8]),
              "original": result["original"], "output": result["output"],
              "similarity": result["similarity"], "scores": {}}
    (RUNS / f"{result['id']}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return jsonify(result)


@app.get("/api/runs")
def api_runs():
    return jsonify(load_runs())


@app.post("/api/runs/<run_id>/scores")
def api_scores(run_id):
    path = RUNS / f"{run_id}.json"
    if not re.fullmatch(r"[0-9a-f]{12}", run_id) or not path.exists():
        abort(404)
    clean = {}
    for name, pair in (request.get_json(silent=True) or {}).items():
        if name not in DETECTORS or not isinstance(pair, dict):
            continue
        entry = {}
        for side in ("before", "after"):
            if pair.get(side) in (None, ""):
                continue
            try:
                value = float(pair[side])
            except (TypeError, ValueError):
                return jsonify(error=f"{name}: enter a number."), 400
            if not 0 <= value <= 100:
                return jsonify(error=f"{name}: scores run from 0 to 100."), 400
            entry[side] = value
        if entry:
            clean[name] = entry
    record = json.loads(path.read_text(encoding="utf-8"))
    record["scores"] = clean
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return jsonify(record)


@app.get("/scores.csv")
def scores_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time", "text", "similarity", "detector", "before", "after", "change"])
    for r in load_runs():
        title = r["title"]
        if title[:1] in "=+-@":  # stop spreadsheets reading text as a formula
            title = "'" + title
        for name, s in r["scores"].items():
            b, a = s.get("before"), s.get("after")
            change = round(a - b, 1) if a is not None and b is not None else ""
            w.writerow([r["time"], title, r["similarity"], name, b, a, change])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=scores.csv"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
