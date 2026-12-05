"""Per-report RaTEScore and RadGraph-F1 of the systems in a texts.json (src.common.metrics.texts), run in the metric's
own virtual environment (setup.sh), never in the project environment.

    <venv>/bin/python src/common/metrics/text_metrics/score.py <out_dir> ratescore|radgraph   # reads <out_dir>/texts.json
    -> <out_dir>/scores_<metric>.json  (system -> per-volume scores, in texts.json order)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

def score(out: Path, metric: str) -> None:
    data = json.loads((out / "texts.json").read_text())
    target = out / f"scores_{metric}.json"
    if target.exists():
        raise SystemExit(f"exists, not overwritten: {target}")
    refs = data["references"]
    if metric == "radgraph":
        from radgraph import F1RadGraph            # pip install radgraph; check the call below against its README
        scorer = F1RadGraph(reward_level="partial", model_type="radgraph-xl")
        def run(hyps):
            _, per_report, _, _ = scorer(hyps=hyps, refs=refs)
            return [float(x) for x in per_report]
    elif metric == "ratescore":
        import inspect
        import math
        # validate all output destinations fresh, before loading the model (main target is guarded above)
        empty0_target = out / "scores_ratescore_empty0.json"
        summary_target = out / "ratescore_empty_report_summary.json"
        partials = (target.with_suffix(".partial.json"), empty0_target.with_suffix(".partial.json"),
                    summary_target.with_suffix(".partial.json"))
        for path in (target, empty0_target, summary_target, *partials):
            if path.exists() or path.is_symlink():
                raise SystemExit(f"exists, not overwritten: {path}")
        from RaTEScore import RaTEScore             # pip install RaTEScore; check the call below against its README
        from RaTEScore import scorer as ratescore_scorer
        from RaTEScore import utils as ratescore_utils
        # verify the exact installed empty-entity rule; refuse to run if another version has a different one
        rule_file = inspect.getsourcefile(ratescore_scorer.RaTEScore.compute_score)
        rule_lines, rule_start = inspect.getsourcelines(ratescore_scorer.RaTEScore.compute_score)
        rule_idx = next((i for i, ln in enumerate(rule_lines)
                         if ln.strip() == "if len(gt_embeds_word) == 0 or len(pred_embeds_word) == 0:"), None)
        if rule_idx is None or rule_lines[rule_idx + 1].strip() != "rate_score.append(0.5)":
            raise SystemExit(f"RaTEScore empty-entity rule not verified in {rule_file}")
        rule_value = 0.5
        summary = {"dataset": data["dataset"], "report_count": len(refs),
                   "native_rule": {"source": Path(rule_file).name,
                                   "condition": "if len(gt_embeds_word) == 0 or len(pred_embeds_word) == 0:",
                                   "condition_line": rule_start + rule_idx,
                                   "value_line": rule_start + rule_idx + 1,
                                   "value": rule_value},
                   "per_system": {}}
        scorer = RaTEScore(use_gpu=True)   # roadmap copy: GPU (scripts/text_metrics_gpu.py), otherwise unchanged
        sentence_presence = {}
        def has_eligible_sentence(text):
            if text not in sentence_presence:
                sentence_presence[text] = bool(ratescore_utils.sentence_split([text])[0])
            return sentence_presence[text]
        main_result = {}
        empty0_result = {}
        for name, hyps in data["systems"].items():
            if len(hyps) != len(refs):
                raise SystemExit(f"{name}: {len(hyps)} hypotheses for {len(refs)} reports")
            main_scores = []
            empty0_scores = []
            empty_flags = []
            no_sentence_fallbacks = 0
            for hyp, ref in zip(hyps, refs):
                hyp_blank = not hyp.strip()
                ref_blank = not ref.strip()
                if hyp_blank or ref_blank:
                    # exact installed source rule (verified above): either side without entities scores 0.5, both blank included
                    s = rule_value
                elif not has_eligible_sentence(hyp) or not has_eligible_sentence(ref):
                    # run_ner has no entity group for text with no eligible sentence.
                    s = rule_value
                    no_sentence_fallbacks += 1
                else:
                    res = scorer.compute_score([hyp], [ref])
                    if len(res) == 1:
                        try:
                            s = float(res[0])
                        except (TypeError, ValueError):
                            raise SystemExit(f"{name}: non-numeric native score {res[0]!r}")
                        if not math.isfinite(s):
                            raise SystemExit(f"{name}: non-finite native score {res[0]!r}")
                    elif len(res) == 0:
                        # native drops the pair when a side yields no eligible sentence (run_ner returns []);
                        # verify with the native sentence_split and apply the same entity-free rule only then
                        if (len(ratescore_utils.sentence_split([hyp])[0]) == 0
                                or len(ratescore_utils.sentence_split([ref])[0]) == 0):
                            s = rule_value
                            no_sentence_fallbacks += 1
                        else:
                            raise SystemExit(f"{name}: native returned no score for a nonblank pair with eligible sentences")
                    else:
                        raise SystemExit(f"{name}: native returned {len(res)} scores for one report pair")
                main_scores.append(s)
                empty_flags.append(hyp_blank)
                empty0_scores.append(0.0 if hyp_blank else s)
            if len(main_scores) != len(refs) or len(empty0_scores) != len(refs):
                raise SystemExit(f"{name}: {len(main_scores)}/{len(empty0_scores)} scores for {len(refs)} reports")
            main_result[name] = main_scores
            empty0_result[name] = empty0_scores
            n_empty = sum(empty_flags)
            mean_native_empty_rule = sum(main_scores) / len(refs)
            mean_empty0 = sum(empty0_scores) / len(refs)
            summary["per_system"][name] = {"reports": len(refs), "empty_hypotheses": n_empty,
                                           "mean_native_empty_rule": mean_native_empty_rule, "mean_empty0": mean_empty0,
                                           "nonblank_no_sentence_fallbacks": no_sentence_fallbacks}
            print(name, n_empty, mean_native_empty_rule, mean_empty0, flush=True)
            target.with_suffix(".partial.json").write_text(json.dumps(main_result) + "\n")
            empty0_target.with_suffix(".partial.json").write_text(json.dumps(empty0_result) + "\n")
            summary_target.with_suffix(".partial.json").write_text(json.dumps(summary) + "\n")
        with open(target, "x") as f:
            f.write(json.dumps(main_result) + "\n")
        with open(empty0_target, "x") as f:
            f.write(json.dumps(empty0_result) + "\n")
        with open(summary_target, "x") as f:
            f.write(json.dumps(summary) + "\n")
        for path in partials:
            path.unlink(missing_ok=True)
        return
    else:
        raise SystemExit("metric must be radgraph or ratescore")
    result = {}
    for name, hyps in data["systems"].items():
        result[name] = run(hyps)
        if len(result[name]) != len(refs):
            raise SystemExit(f"{name}: {len(result[name])} scores for {len(refs)} reports")
        print(metric, name, sum(result[name]) / len(refs), flush=True)
        target.with_suffix(".partial.json").write_text(json.dumps(result) + "\n")
    target.write_text(json.dumps(result) + "\n")
    target.with_suffix(".partial.json").unlink(missing_ok=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]), sys.argv[2])
