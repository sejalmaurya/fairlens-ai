# Design
CSV: group (category), y_true (0/1), score (0–1).
The threshold converts scores into binary predictions.
Demographic parity gap = highest minus lowest positive prediction rate.
Equalized odds gap = maximum of the between-group TPR and FPR gaps.
Undefined rates are not replaced with zero. Interpret metrics alongside sample sizes and the real-world use case.
This tool evaluates existing AI model scores; it does not train an eligibility model.
