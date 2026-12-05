# GEM, grounded explanation module (after scoring; changes no report)

| file | does | stage |
|---|---|---|
| claims.py, labels.py | report sentences as claims, support labels against the model's evidence | 19 |
| kb.py, kb/gem_kb.json | knowledge relations retrieved per claim | 19 |
| assemble.py, run.py | explanation bundle per report | 19 |
| rag.py | LLM-written cited explanation with a deterministic faithfulness gate | 19 |
| flags.py | claim risk flags, threshold chosen on dev | 19 |
| examples/ | example selection, export, LLM comparison | 19 |
