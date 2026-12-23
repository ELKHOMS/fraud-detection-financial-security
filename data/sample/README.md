# Demo sample

`creditcard_sample.csv`: **real rows** from the ULB "Credit Card Fraud Detection" dataset:
all 492 fraud transactions plus 10,000 genuine transactions drawn at random (seed 42),
sorted by `Time`. A `tx_id` column was added.

Its fraud share (4.7%) is far higher than in the full data (0.17%), so it is for the demo
and CI only. Every metric in the main README comes from the full dataset.

Rebuild it: `python -m fraudguard download && python -m fraudguard make-sample`

Source and licence: see the "Dataset" section of the main README.
