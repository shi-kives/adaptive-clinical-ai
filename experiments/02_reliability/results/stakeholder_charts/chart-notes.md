# Open-set deferral with prototype-distance OSR

- Test sample: 2,000 images; 500 each from known classes 3/6 and held-out classes 5/8.
- Primary OSR: class-conditional nearest-prototype squared-L2 radii. Held-out classes are absent from prototype and retrieval indexes. UNKNOWN immediately DEFERs; KNOWN passes to the existing uncertainty policy.
- Validation known acceptance: 95.57%; known false-reject 4.43%. Leave-one-class-out pseudo-unknown rejection: 96.71%.
- Actual held-out test OSR recall: 11.80%; known false-reject: 9.10%. k-NN ablation unknown recall: 12.30%, known false-reject: 4.00%.
- Final actions: `{"ACCEPT": 1786, "DEFER": 212, "REVIEW": 2}`.

The simulation-to-test gap is substantial. Validation classes omitted one at a time did not adequately model the true held-out classes. Report this gap explicitly; the results do not demonstrate dependable unknown-class detection. The validation accepted-error cap is a calibration rule, not a test guarantee.
