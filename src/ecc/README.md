# ECC, evidence consistency check

| file | does | stage |
|---|---|---|
| phrases.py | phrase bank: the most frequent training sentence per finding | 13 |
| decision_rule.py | three-way decision rule: present / absent / unknown per finding from the calibrated probability, thresholds per finding fitted on dev | 15 |
| override.py | drops draft sentences that contradict the decisions or mention an unknown finding, then completion | 15 |
| completion.py | states each present finding the report does not state, in its region | 14, 15 |
| consensus.py | evidence-consistency filter, then consensus edit of the draft: adds / removes sentences of the K nearest training reports (query: image, evidence and the draft's own text) while their mean BLEU-4 rises, under evidence locks, no sentence with a digit or on an unknown finding | 15 |
| gate.py, gate_select.py | optional confidence gate: low-confidence present decisions become unknown; threshold chosen on dev | 15 |
