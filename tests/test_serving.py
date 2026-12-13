import json
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from decide_anything.data.items import row_items
from decide_anything.inference import Predictor
from decide_anything.serving import SYSTEM_ONE_PATH, Batcher, RequestError, answer_rows, make_server, parse_request
from test_checkpoint import new_model, perturb
from test_items import row
from test_trainer import mood_row

ROOT = Path(__file__).resolve().parents[1]
TEMPERATURES = {0: 1.5, 1: 2.0, 2: 0.7}
LONG = {"state": "word " * 3000, "questions": row()["questions"]}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost through a proxy


@pytest.fixture(scope="module")
def folder(tiny_backbone, tmp_path_factory):
    model = perturb(new_model(tiny_backbone("qwen3")))
    model.config.temperatures = dict(TEMPERATURES)
    out = tmp_path_factory.mktemp("serving") / "model"
    model.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def predictor(folder):
    return Predictor(folder, device="cpu", max_length=1024)


def requests():
    return [{"state": r["state"], "questions": r["questions"]}
            for r in (row("a"), mood_row(1), row("b", state={"text": "the invoice was paid"}), mood_row(2))]


def expected(predictor, request):
    """The System One answers that `Predictor.predict` implies, at the model's temperatures."""
    answers = {}
    for qid, p in predictor.predict(request).items():
        kind, probabilities = request["questions"][qid]["type"], p["probabilities"]
        if kind == "noul":
            answers[qid] = {"type": "noul", "noul": probabilities["true"]}
        else:
            answers[qid] = {"type": kind, kind: int(p["answer"]) if kind == "score" else p["answer"],
                            "probabilities": probabilities, "confidence": max(probabilities.values())}
    return answers


def assert_answers(got, want):
    """Answers equal, with probabilities to 1e-5: rows scored in another batch differ in the last digits."""
    assert list(got) == list(want)
    for qid, a in want.items():
        b = got[qid]
        assert b.keys() == a.keys() and b["type"] == a["type"]
        assert b[a["type"]] == pytest.approx(a[a["type"]], abs=1e-5)
        if "probabilities" in a:
            assert list(b["probabilities"]) == list(a["probabilities"])
            assert b["probabilities"] == pytest.approx(a["probabilities"], abs=1e-5)
            assert b["confidence"] == pytest.approx(a["confidence"], abs=1e-5)


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def call(url, body=None, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=60) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_parse_request():
    body = {"model": "tiny", **requests()[0]}
    assert parse_request(body) == {"id": "request", **requests()[0]}
    cases = {
        "the body must be a JSON object": [],
        "request: state must be a string or a JSON object": {"questions": body["questions"]},
        "request: questions must be a non-empty object": {"state": "x", "questions": {}},
        "request/q: type must be one of noul, choice, score": {"state": "x", "questions": {
            "q": {"type": "box", "instructions": "?"}}},
        "request/q: choice criteria must be an object with at least 2 options": {"state": "x", "questions": {
            "q": {"type": "choice", "instructions": "?"}}},
        "request/q: 256 options; the model takes at most 255 options per choice": {"state": "x", "questions": {
            "q": {"type": "choice", "instructions": "?", "criteria": {f"o{i}": None for i in range(256)}}}},
    }
    for message, case in cases.items():
        with pytest.raises(RequestError, match=re.escape(message)):
            parse_request(case)
    with pytest.raises(RequestError, match="3 options; the model takes at most 2"):
        parse_request({"state": "x", "questions": {"q": {"type": "score", "instructions": "?",
                                                         "criteria": ["a", "b", "c"]}}}, max_options=2)


def test_answer_rows(predictor):
    good, other = requests()[:2]
    wide = {"state": "x", "questions": {"q": {"type": "choice", "instructions": "?",
                                              "criteria": {f"o{i}": None for i in range(256)}}}}
    results = answer_rows(predictor, [good, LONG, wide, other])

    assert isinstance(results[1], RequestError)
    assert str(results[1]) == ("question overdue, team, urgency is longer than the maximum model length "
                               "(1,024 tokens)")
    assert isinstance(results[2], RequestError) and str(results[2]) == "q: 256 options; at most 255"
    for index, request in ((0, good), (3, other)):
        assert_answers(results[index]["answers"], expected(predictor, request))
        items, _ = row_items(0, request, predictor.encoder, 1024, joint=True, require_gold=False)
        assert results[index]["usage"] == {"input_tokens": sum(len(item.ids) for item in items)}
    assert isinstance(results[0]["answers"]["urgency"]["score"], int)


def test_batcher_scores_queued_rows_together():
    gate, calls = threading.Event(), []

    def score(rows):
        calls.append(list(rows))
        if len(calls) == 1:
            gate.wait(10)
        return [RequestError("bad row") if r == "bad" else {"row": r} for r in rows]

    batcher = Batcher(score, max_batch=3)
    with ThreadPoolExecutor(6) as pool:
        first = pool.submit(batcher.submit, 0)
        wait_until(lambda: len(calls) == 1)  # the worker is busy with row 0
        later = [pool.submit(batcher.submit, r) for r in (1, 2, "bad", 4, 5)]
        wait_until(lambda: batcher._queue.qsize() == 5)
        gate.set()
        assert first.result() == {"row": 0}
        assert [f.result() for f in (later[0], later[1], later[3], later[4])] == [{"row": r} for r in (1, 2, 4, 5)]
        with pytest.raises(RequestError, match="bad row"):
            later[2].result()
    assert calls == [[0], [1, 2, "bad"], [4, 5]]
    batcher.close()
    assert not batcher._worker.is_alive()


def test_batcher_failures(capsys):
    def boom(rows):
        raise RuntimeError("out of memory")

    batcher = Batcher(boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        batcher.submit({})
    assert "scoring failed: RuntimeError: out of memory" in capsys.readouterr().err
    batcher.close()
    with pytest.raises(RuntimeError, match="the batcher is closed"):
        batcher.submit({})

    batcher = Batcher(lambda rows: [])
    with pytest.raises(ValueError, match="score returned 0 results for 1 rows"):
        batcher.submit({})
    batcher.close()
    with pytest.raises(ValueError, match="max_batch must be positive"):
        Batcher(boom, max_batch=0)


def test_server(predictor):
    server = make_server(predictor, name="tiny", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert call(url + "/health") == (200, {"status": "ready", "model": "tiny"})
        assert call(url + "/v1/models") == (200, {"object": "list", "data": [{"id": "tiny", "object": "model"}]})
        assert call(url + "/nowhere")[0] == 404
        assert call(url + "/v1/other", {})[0] == 404

        for request in requests():
            status, got = call(url + SYSTEM_ONE_PATH, {"model": "tiny", **request})
            assert status == 200 and got["model"] == "tiny" and got["usage"]["input_tokens"] > 0
            assert_answers(got["answers"], expected(predictor, request))

        # Eight requests sent together: the first is scored alone, the seven that queue behind it in one batch, where
        # the too-long ones are refused and the others answered.
        original, sizes = server.batcher.score, []

        def score(rows):
            if not sizes:
                wait_until(lambda: server.batcher._queue.qsize() == 7)
            sizes.append(len(rows))
            return original(rows)

        server.batcher.score = score
        bodies = [requests()[0], LONG] * 4
        with ThreadPoolExecutor(len(bodies)) as pool:
            results = list(pool.map(lambda body: call(url + SYSTEM_ONE_PATH, body), bodies))
        assert sizes == [1, 7]
        assert [status for status, _ in results] == [200, 422] * 4
        for status, got in results[::2]:
            assert_answers(got["answers"], expected(predictor, requests()[0]))
        assert "longer than the maximum model length" in results[1][1]["error"]
        server.batcher.score = original

        assert call(url + SYSTEM_ONE_PATH, raw=b"{not json")[1]["error"].startswith("the body is not JSON")
        assert call(url + SYSTEM_ONE_PATH, raw=b"") == (422, {"error": "the body is not JSON: Expecting value: line 1 "
                                                                       "column 1 (char 0)"})
        assert call(url + SYSTEM_ONE_PATH, {"state": "x"}) == (422, {"error": "request: questions must be a "
                                                                              "non-empty object"})
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert not server.batcher._worker.is_alive()


def test_serve_command(folder):
    process = subprocess.Popen([sys.executable, "-m", "decide_anything", "serve", str(folder), "--port", "0",
                                "--device", "cpu", "--max-batch", "4"],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = process.stdout.readline()
        found = re.search(r"serving model at (http://[^/]+)/v1/systemone on cpu; questions joint; temperatures "
                          r"noul 1\.500, choice 2\.000, score 0\.700; batches of up to 4", line)
        assert found, line + process.stderr.read()
        assert call(found[1] + "/health") == (200, {"status": "ready", "model": "model"})
        status, got = call(found[1] + SYSTEM_ONE_PATH, requests()[1])
        assert status == 200 and list(got["answers"]) == ["mood"]
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=30) == 130
        assert process.stderr.read().strip().endswith("python -m decide_anything serve: interrupted")
    finally:
        process.kill()
        process.wait()
