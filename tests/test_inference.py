from types import SimpleNamespace

import pytest
import torch

from conftest import legacy, tokenizer
from decide_anything.backbones.loading import load_backbone
from decide_anything.backbones.lora import add_lora
from decide_anything.config import LoraConfig, ModelConfig
from decide_anything.data.batching import collate, pad_token_id, token_chunks
from decide_anything.data.encoding import PromptEncoder
from decide_anything.data.items import build_items
from decide_anything.inference import Predictor, ScoredQuestion, score_items
from test_checkpoint import new_model, perturb
from test_items import CHOICE, NOUL, SCORE, STATE, row


def rows():
    """Rows of different lengths: no gold, a longer state, gold (unused by predict), no id."""
    return [
        {"id": "a", "state": STATE, "questions": {"overdue": NOUL, "team": CHOICE, "urgency": SCORE}},
        {"id": "b", "state": {**STATE, "notes": "paid late again " * 30}, "questions": {"team": CHOICE}},
        row("c"),
        {"state": "short", "questions": {"urgency": SCORE, "overdue": NOUL}},
    ]


def assert_same_predictions(a, b):
    assert [list(r) for r in a] == [list(r) for r in b]
    for ra, rb in zip(a, b):
        for qid in ra:
            assert ra[qid]["answer"] == rb[qid]["answer"]
            assert ra[qid]["probabilities"] == pytest.approx(rb[qid]["probabilities"], abs=1e-5)


def test_score_items_matches_one_forward_pass(tiny_backbone):
    model = perturb(new_model(tiny_backbone("qwen3")))
    encoder = PromptEncoder(model.tokenizer, model.config.template)
    items, _ = build_items(rows(), encoder, 4096, require_gold=False)
    lengths = [len(item.ids) for item in items]
    assert len(token_chunks(lengths, range(len(items)), 300, 3)) > 2

    model.train()
    scored = score_items(model, items, max_tokens=300, max_sequences=3)
    assert model.training
    model.eval()
    with torch.no_grad():
        full = model(collate(items, pad_token_id(model.tokenizer)))
    questions = [(item, q) for item in items for q in item.questions]
    assert len(scored) == len(questions) == 9
    for k, (s, (item, q)) in enumerate(zip(scored, questions)):
        assert (s.row, s.id, s.qid, s.qtype, s.option_ids, s.target, s.label) == \
               (item.row, item.id, q.qid, q.qtype, q.option_ids, q.target, q.label)
        assert s.logits.dtype == torch.float32 and s.logits.device.type == "cpu"
        torch.testing.assert_close(s.logits, full[k, :len(q.option_ids)], atol=1e-5, rtol=1e-5)
    assert [s.id for s in scored] == ["a"] * 3 + ["b", "c", "c", "c", "row-3", "row-3"]
    assert scored[4].target is not None and scored[0].target is None
    assert score_items(model, []) == []


def test_scored_question():
    q = ScoredQuestion(0, "r", "team", 1, ["x", "y", "z"], torch.tensor([2.0, 1.0, 0.0]), None, None)
    torch.testing.assert_close(q.probabilities(2.0), torch.tensor([1.0, 0.5, 0.0]).softmax(-1))
    prediction = q.prediction()
    assert prediction["answer"] == "x"
    assert prediction["probabilities"] == pytest.approx(dict(zip("xyz", torch.tensor([2.0, 1.0, 0.0]).softmax(-1).tolist())))


def test_predict(tiny_backbone):
    model = perturb(new_model(tiny_backbone("qwen3")))
    model.config.temperatures = {0: 1.0, 1: 2.0, 2: 0.5}
    predictor = Predictor(model)
    assert predictor.questions == "joint" and predictor.temperatures == {0: 1.0, 1: 2.0, 2: 0.5}
    data = rows()
    out = predictor.predict(data)
    scored, dropped = predictor.score(data)
    assert dropped == [] and len(scored) == 9
    assert [list(p) for p in out] == [list(r["questions"]) for r in data]
    for q in scored:
        assert out[q.row][q.qid] == q.prediction(model.config.temperatures[q.qtype])
        p = out[q.row][q.qid]["probabilities"]
        assert sum(p.values()) == pytest.approx(1.0) and out[q.row][q.qid]["answer"] == max(p, key=p.get)
    team = next(q for q in scored if q.row == 0 and q.qid == "team")
    assert list(out[0]["team"]["probabilities"].values()) == pytest.approx((team.logits / 2.0).softmax(-1).tolist())
    assert list(out[0]["overdue"]["probabilities"]) == ["true", "false"]
    assert list(out[0]["team"]["probabilities"]) == list(CHOICE["criteria"])
    assert list(out[0]["urgency"]["probabilities"]) == ["0", "1", "2"]
    # Alone, a row runs in another pass shape: the same numbers up to float rounding.
    assert_same_predictions([predictor.predict(data[0])], [out[0]])
    assert_same_predictions([predictor.predict({k: v for k, v in data[2].items() if k != "gold"})], [out[2]])
    assert predictor.predict([]) == []


def test_separate_and_joint(tiny_backbone):
    model = perturb(new_model(tiny_backbone("qwen3")))
    data = rows()
    joint = Predictor(model).predict(data)
    separate = Predictor(model, questions="separate").predict(data)
    assert_same_predictions([joint[1]], [separate[1]])  # one question: the same sequence either way
    assert joint[0]["team"]["probabilities"] != pytest.approx(separate[0]["team"]["probabilities"], abs=1e-5)


def test_long_questions_are_not_scored(tiny_backbone):
    model = perturb(new_model(tiny_backbone("qwen3")))
    encoder = PromptEncoder(model.tokenizer, model.config.template)
    items, _ = build_items(rows(), encoder, 4096, require_gold=False)
    longest_other = max(len(item.ids) for item in items if item.id != "b")
    assert len(next(item for item in items if item.id == "b").ids) > longest_other

    predictor = Predictor(model, questions="separate", max_length=longest_other)
    out = predictor.predict(rows())
    assert out[1] == {"team": None} and all(p is not None for r in out[:1] + out[2:] for p in r.values())
    assert predictor.score(rows())[1] == [("b", "team")]


@pytest.mark.parametrize("lora", [False, True])
def test_loads_a_folder(tiny_backbone, tmp_path, lora):
    model = perturb(new_model(tiny_backbone("qwen3"), *(["model.lora.r=4"] if lora else [])))
    model.config.temperatures = {0: 1.5, 1: 0.8, 2: 2.0}
    model.save_pretrained(tmp_path / "m")
    loaded = Predictor(tmp_path / "m", device="cpu")
    assert loaded.questions == "joint" and loaded.temperatures == {0: 1.5, 1: 0.8, 2: 2.0}
    assert_same_predictions(loaded.predict(rows()), Predictor(model).predict(rows()))


@pytest.mark.parametrize("questions", ["separate", "joint"])
def test_matches_legacy_predictor(tiny_backbone, tmp_path, questions):
    checkpoint, old, prompts, inference = legacy("checkpoint"), legacy("model"), legacy("prompts"), legacy("inference")
    folder = tiny_backbone("qwen3")
    backbone = add_lora(load_backbone(ModelConfig(name=str(folder), device="cpu")), LoraConfig(r=4), seed=1)
    decision = perturb(old.DecisionModel(backbone, old.CosineHead(64, 32), "noncausal"))
    run = SimpleNamespace(model=SimpleNamespace(name=str(folder), revision=None),
                          data=SimpleNamespace(questions=questions))
    checkpoint.save(decision, prompts.Prompt(tokenizer("qwen3")), tmp_path / "old", run, {0: 1.1, 1: 1.7, 2: 0.6})
    data = [{**r, "id": r.get("id", "d")} for r in rows()]
    expected = inference.Predictor(tmp_path / "old", device="cpu").predict(data)
    assert_same_predictions(Predictor(tmp_path / "old", device="cpu").predict(data), expected)


def test_errors(tiny_backbone):
    model = new_model(tiny_backbone("qwen3"))
    with pytest.raises(ValueError, match="questions must be 'separate' or 'joint', got 'both'"):
        Predictor(model, questions="both")
    with pytest.raises(ValueError, match="row 1: questions must be a non-empty object"):
        Predictor(model).predict([rows()[0], {"state": "x"}])
    with pytest.raises(ValueError, match="a: gold must be an object"):
        Predictor(model).score(rows(), require_gold=True)
