import json
import random
import torch
import pytest

from experiments.qwen3.run import load_model, make_parser, train


class FixedTokenizer:
    eos_token_id = None

    def apply_chat_template(self, *args, **kwargs):
        return torch.tensor([[2, 14, 9, 17]])

    def decode(self, ids, **kwargs):
        return "same target"


def test_resume_exact_group_boundary(tmp_path):
    torch.set_num_threads(1)
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"prompt": f"p{i}", "answer": "same target"}) + "\n"
                            for i in range(5)))
    def execute(name, extra=()):
        args = make_parser().parse_args(["train", "--model", "synthetic", "--device", "cpu",
            "--dtype", "float32", "--seed", "20261206", "--dataset", str(data),
            "--checkpoint", str(tmp_path / f"{name}.pt"), "--output", str(tmp_path / f"{name}.json"),
            "--rollouts", "4", "--max-new-tokens", "6", "--initial-on", ".5", "--cost-weight", ".5",
            "--allow-cost-only", "--compact-records", *extra])
        random.seed(args.seed)
        model, _, _, rev, dev, dtype = load_model(args)
        train(model, FixedTokenizer(), rev, dev, dtype, args)
    execute("continuous")
    resume = str(tmp_path / "resume.pt")
    execute("interrupted", ["--resume-state", resume, "--stop-after-groups", "2"])
    assert not (tmp_path / "interrupted.pt").exists()
    assert json.loads((tmp_path / "interrupted.json").read_text())["completed_groups"] == 2
    with pytest.raises(ValueError, match="identity"):
        execute("bad", ["--resume-state", resume, "--resume", "--cost-weight", ".4"])
    execute("resumed", ["--resume-state", resume, "--resume"])
    a, b = [torch.load(tmp_path / f"{name}.pt", map_location="cpu", weights_only=True)
            for name in ("continuous", "resumed")]
    for key in a["head_state_dict"]:
        assert torch.equal(a["head_state_dict"][key], b["head_state_dict"][key])
    x, y = [json.loads((tmp_path / f"{name}.json").read_text())
            for name in ("continuous", "resumed")]
    assert x["records"] == y["records"]
    assert x["updates"] == y["updates"] > 0
    assert x["completed_groups"] == y["completed_groups"] == 5
