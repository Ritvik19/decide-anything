"""An HTTP server for a decision model, speaking the System One protocol, with concurrent requests scored together.

    python -m decide_anything serve runs/tiny/model --port 8810

POST /v1/systemone, one row per request, in the row format without gold:
    {"model"?, "state": str | object, "questions": {qid: {"type": "noul" | "choice" | "score", "instructions",
     "criteria"}}}
-> 200 {"model", "answers": {qid: answer}, "usage": {"input_tokens"}}, each answer at the model's temperature for its
   question type:
    choice  {"type": "choice", "choice": option, "probabilities": {option: p}, "confidence": top p}
    score   {"type": "score", "score": level, "probabilities": {level: p}, "confidence": top p}
    noul    {"type": "noul", "noul": p(true)}
-> 422 {"error"} for a request the model cannot answer: malformed, a question longer than the maximum length (never
   truncated), or more options than the model has answer codes. The capacity refusals contain "longer than the
   maximum model length" or "options per choice", which System One clients read as unsupported rather than failed.
-> 500 {"error"} when scoring fails.
GET /health and GET /v1/models answer once the model is loaded; the port opens only then.

Threads: every connection gets a thread that parses its request, queues the row and waits. One worker thread owns the
model: whenever it is free it takes every queued row, up to `max_batch`, and scores them in one call (`answer_rows`).
A lone request is scored at once; under load, batches fill by themselves.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .data.encoding import MAX_OPTIONS
from .data.items import Item, row_items
from .data.schema import QUESTION_TYPES, Row, check_row
from .inference import Predictor, ScoredQuestion, score_items
from .utils import require

SYSTEM_ONE_PATH = "/v1/systemone"
DEFAULT_PORT = 8810

Response = dict[str, Any]
Result = Response | Exception


class RequestError(ValueError):
    """A request the model cannot answer: sent back as 422, and not worth retrying."""


def parse_request(body: Any, max_options: int = MAX_OPTIONS) -> Row:
    """Read a request body as a row to score.

    Args:
        body: The decoded JSON body.
        max_options: Most options a question may have: the model's answer codes.

    Returns:
        The row: its state and questions. Other fields of the body are ignored.

    Raises:
        RequestError: If the body is not a valid row without gold, or a question has too many options.
    """
    if not isinstance(body, dict):
        raise RequestError("the body must be a JSON object")
    row: Row = {"id": "request", "state": body.get("state"), "questions": body.get("questions")}
    try:
        check_row(row, require_gold=False)
    except ValueError as error:
        raise RequestError(str(error)) from None
    for qid, question in row["questions"].items():
        count = len(question.get("criteria") or ())
        if question["type"] != "noul" and count > max_options:
            raise RequestError(f"request/{qid}: {count} options; the model takes at most {max_options} options per "
                               "choice")
    return row


def answer(scored: ScoredQuestion, temperature: float = 1.0) -> Response:
    """One question's System One answer, at `temperature`."""
    prediction = scored.prediction(temperature)
    probabilities = prediction["probabilities"]
    kind = QUESTION_TYPES[scored.qtype]
    if kind == "noul":
        return {"type": "noul", "noul": probabilities["true"]}
    value = int(prediction["answer"]) if kind == "score" else prediction["answer"]
    return {"type": kind, kind: value, "probabilities": probabilities, "confidence": max(probabilities.values())}


def answer_rows(predictor: Predictor, rows: Sequence[Row]) -> list[Result]:
    """Answer rows in one scoring pass.

    Each row is encoded on its own, so a row that cannot be answered is refused alone and the others are still
    scored together.

    Args:
        predictor: The model, with its question packing, maximum length and token budget.
        rows: Rows without gold.

    Returns:
        One result per row: `{"answers": {qid: answer}, "usage": {"input_tokens"}}`, or a `RequestError` for a row
        that does not encode or has a question longer than `predictor.max_length`.
    """
    results: list[Result | None] = [None] * len(rows)
    items: list[Item] = []
    for index, row in enumerate(rows):
        try:
            row_its, dropped = row_items(index, row, predictor.encoder, predictor.max_length,
                                         joint=predictor.questions == "joint", require_gold=False)
        except ValueError as error:
            results[index] = RequestError(str(error))
            continue
        if dropped:
            results[index] = RequestError(f"question {', '.join(qid for _, qid in dropped)} is longer than the "
                                          f"maximum model length ({predictor.max_length:,} tokens)")
            continue
        items += row_its
    answers: list[dict[str, Response]] = [{} for _ in rows]
    for scored in score_items(predictor.model, items, predictor.max_tokens):
        answers[scored.row][scored.qid] = answer(scored, predictor.temperatures.get(scored.qtype, 1.0))
    tokens = [0] * len(rows)
    for item in items:
        tokens[item.row] += len(item.ids)
    for index, row in enumerate(rows):
        if results[index] is None:
            results[index] = {"answers": {str(qid): answers[index][str(qid)] for qid in row["questions"]},
                              "usage": {"input_tokens": tokens[index]}}
    return results  # type: ignore[return-value]


@dataclass
class _Request:
    row: Row
    done: threading.Event = field(default_factory=threading.Event)
    result: Result | None = None


class Batcher:
    """Collects rows submitted from many threads and scores them in batches on one worker thread.

    The worker takes every row queued so far, up to `max_batch`, and passes them to `score` in one call; each
    submitting thread waits for its own result.

    Args:
        score: Scores rows: one result per row, a response or an exception to raise in the submitting thread. An
            exception raised by `score` itself is the result of every row of the call.
        max_batch: Most rows per call.

    Raises:
        ValueError: If `max_batch` is not positive.
    """

    def __init__(self, score: Callable[[list[Row]], Sequence[Result]], max_batch: int = 16):
        require(max_batch > 0, f"max_batch must be positive, got {max_batch}")
        self.score = score
        self.max_batch = max_batch
        self._queue: queue.Queue[_Request | None] = queue.Queue()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="decide-anything-batcher", daemon=True)
        self._worker.start()

    def submit(self, row: Row) -> Response:
        """Queue a row and wait for its result.

        Raises:
            Exception: The row's exception, such as a `RequestError`.
            RuntimeError: If the batcher is closed.
        """
        if self._closed:
            raise RuntimeError("the batcher is closed")
        request = _Request(row)
        self._queue.put(request)
        request.done.wait()
        if isinstance(request.result, BaseException):
            raise request.result
        return request.result  # type: ignore[return-value]

    def close(self) -> None:
        """Stop the worker once the rows queued before have been scored."""
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._worker.join()

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            batch, stop = [first], False
            while len(batch) < self.max_batch:
                try:
                    request = self._queue.get_nowait()
                except queue.Empty:
                    break
                if request is None:
                    stop = True
                    break
                batch.append(request)
            try:
                results = list(self.score([r.row for r in batch]))
                require(len(results) == len(batch), f"score returned {len(results)} results for {len(batch)} rows")
            except Exception as error:  # every row of the call fails; the server keeps running
                print(f"scoring failed: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                results = [error] * len(batch)
            for request, result in zip(batch, results):
                request.result = result
                request.done.set()
            if stop:
                return


class DecisionServer(ThreadingHTTPServer):
    """A threaded HTTP server that answers System One requests through a `Batcher`.

    Args:
        address: `(host, port)`; port 0 picks a free port, read back from `server_address`.
        batcher: Scores the requests' rows.
        model_name: The model's name in responses.

    Example:
        >>> server = make_server(Predictor("runs/tiny/model"), name="tiny", port=0)
        >>> threading.Thread(target=server.serve_forever, daemon=True).start()
        >>> ...
        >>> server.shutdown(); server.server_close()
    """

    request_queue_size = 128  # the default 5 makes Linux reset connections when a client opens more at once
    daemon_threads = True

    def __init__(self, address: tuple[str, int], batcher: Batcher, model_name: str):
        self.batcher = batcher
        self.model_name = model_name
        super().__init__(address, _Handler)

    def server_close(self) -> None:
        """Close the socket and stop the batcher's worker."""
        super().server_close()
        self.batcher.close()


def make_server(
    predictor: Predictor,
    *,
    name: str,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    max_batch: int = 16,
) -> DecisionServer:
    """A server answering with `predictor`, bound and ready: run it with `serve_forever()`.

    Args:
        predictor: The model and its scoring settings.
        name: The model's name in responses.
        host: Address to listen on.
        port: Port to listen on; 0 picks a free one.
        max_batch: Most rows scored together.

    Returns:
        The server. `shutdown()` from another thread stops `serve_forever`; `server_close()` frees the port and
        stops the batcher.
    """
    batcher = Batcher(lambda rows: answer_rows(predictor, rows), max_batch)
    try:
        return DecisionServer((host, port), batcher, name)
    except BaseException:
        batcher.close()
        raise


class _Handler(BaseHTTPRequestHandler):
    server: DecisionServer

    def do_GET(self) -> None:
        path = self.path.rstrip("/")
        if path == "/health":
            self._send(200, {"status": "ready", "model": self.server.model_name})
        elif path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": self.server.model_name, "object": "model"}]})
        else:
            self._send(404, {"error": f"no such path: {self.path}"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != SYSTEM_ONE_PATH:
            self._send(404, {"error": f"no such path: {self.path}; POST to {SYSTEM_ONE_PATH}"})
            return
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                request = json.loads(body)
            except json.JSONDecodeError as error:
                raise RequestError(f"the body is not JSON: {error}") from None
            response = self.server.batcher.submit(parse_request(request))
        except RequestError as error:
            self._send(422, {"error": str(error)})
        except Exception as error:
            self._send(500, {"error": f"{type(error).__name__}: {error}"})
        else:
            self._send(200, {"model": self.server.model_name, **response})

    def _send(self, status: int, values: Response) -> None:
        body = json.dumps(values).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # no access log on stderr
        pass
