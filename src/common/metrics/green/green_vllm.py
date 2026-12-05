"""GREEN with vLLM generation (throughput); prompts and parsing are the official package's (Stanford-AIMI/GREEN).
Run with the interpreters of src/common/metrics/green/setup.sh (the LLM-metrics stage does this).


  prep  (venv_green) <texts.json> <work_dir> <system>...  make_prompt + the package chat template + its tokenizer
                     (add_eos_token=True, as GREEN.__init__) -> <work>/prompts_<system>.json (token ids per report)
  gen   (venv_vllm)  <work_dir> <system>...               greedy decoding of the same token ids with the published model
                     (float16, max total length 2048 like the package's generate) -> <work>/gen_<system>.json
  parse (venv_green) <texts.json> <work_dir> <out_dir> <system>...  decode(prompt+generation, skip_special_tokens),
                     clean_responses, GREEN.compute_green / parse_error_counts -> <out>/green_<system>.json (same format
                     as the package scorer)
"""
import json
import os
import sys
import time
from pathlib import Path

MODEL = "StanfordAIMI/GREEN-RadLlama2-7b"
MAXLEN = 2048


def tokenizer():
    from transformers import AutoTokenizer
    from green_score.green import GREEN   # noqa: F401  (chat template below is the package's)
    tok = AutoTokenizer.from_pretrained(MODEL, add_eos_token=True, use_fast=True, trust_remote_code=True, padding_side="left")
    import inspect, re
    from green_score import green as G
    src = inspect.getsource(G.GREEN.__init__)
    tok.chat_template = eval(re.search(r'chat_template = (".*?")\n', src).group(1))
    tok.pad_token = tok.eos_token
    return tok


def prep(texts_path, work, systems):
    from green_score.utils import make_prompt
    tok = tokenizer()
    texts = json.loads(Path(texts_path).read_text())
    work.mkdir(parents=True, exist_ok=True)
    for s in systems:
        target = work / f"prompts_{s}.json"
        if target.exists():
            continue
        ids = []
        for r, h in zip(texts["references"], texts["systems"][s]):
            chat = [{"from": "human", "value": make_prompt(r, h)}, {"from": "gpt", "value": ""}]
            t = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            ids.append(tok(t, truncation=True, max_length=MAXLEN)["input_ids"])
        target.write_text(json.dumps(ids))
        print(s, len(ids), "prompts, max len", max(map(len, ids)), flush=True)


def gen(work, systems):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(MODEL, dtype="float16", max_model_len=MAXLEN, seed=0, skip_tokenizer_init=True,   # token ids in/out; the package tokenizer decodes in parse
              gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", 0.45)), enforce_eager=os.environ.get("VLLM_EAGER", "0") == "1")
    for s in systems:
        target = work / f"gen_{s}.json"
        if target.exists():
            continue
        ids = json.loads((work / f"prompts_{s}.json").read_text())
        params = [SamplingParams(temperature=0.0, max_tokens=max(1, MAXLEN - len(p))) for p in ids]
        t0 = time.time()
        outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids], params)
        secs = time.time() - t0
        target.write_text(json.dumps({"seconds": secs, "gen": [list(o.outputs[0].token_ids) for o in outs]}))
        print(s, len(ids), f"{secs / len(ids):.3f} s/pair", flush=True)


def parse(texts_path, work, out, systems):
    from green_score.green import GREEN
    from green_score.utils import clean_responses
    tok = tokenizer()
    scorer = GREEN(None, output_dir=str(out / "tmp"))
    texts = json.loads(Path(texts_path).read_text())
    out.mkdir(parents=True, exist_ok=True)
    for s in systems:
        target = out / f"green_{s}.json"
        if target.exists():
            continue
        ids = json.loads((work / f"prompts_{s}.json").read_text())
        g = json.loads((work / f"gen_{s}.json").read_text())
        hyps = texts["systems"][s]
        rows = []
        for i, (p, o) in enumerate(zip(ids, g["gen"])):
            resp = clean_responses(tok.decode(p + o, skip_special_tokens=True))
            green = scorer.compute_green(resp)
            sig = scorer.compute_error_count(resp)
            insig = scorer.parse_error_counts(resp, scorer.categories[1])[0]
            rows.append({"volume": texts["volumes"][i], "green": green, "green_empty0": 0.0 if not hyps[i].strip() else green,
                         "significant": sig[:6], "significant_total": sum(x for x in sig[:6] if x is not None),
                         "insignificant": insig, "matched": sig[6], "empty_candidate": not hyps[i].strip(), "analysis": resp})
        vals = [r["green"] for r in rows if r["green"] is not None]
        with open(target, "x") as f:
            json.dump({"system": s, "model": MODEL, "backend": "vLLM greedy, package prompt/template/parser", "n": len(rows),
                       "seconds": g["seconds"], "seconds_per_pair": g["seconds"] / max(len(rows), 1),
                       "mean_native": sum(vals) / max(len(vals), 1), "unparsed": len(rows) - len(vals), "rows": rows}, f, default=str)
        print(s, "mean", sum(vals) / max(len(vals), 1), "unparsed", len(rows) - len(vals), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    elif cmd == "gen":
        gen(Path(sys.argv[2]), sys.argv[3:])
    else:
        parse(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:])
