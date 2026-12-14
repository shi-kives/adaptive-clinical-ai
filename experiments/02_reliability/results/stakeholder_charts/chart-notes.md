# Open-set deferral pilot: chart notes

The classes_7 model automatically accepted 99/100 sampled cases.
Among the 50 known-class cases (classes 3 and 6), it predicted
49 correctly (98.0%). Among 50
held-out cases (classes 5 and 8), it auto-accepted 49
and routed 1 to a clinician. Mixed-set ACCEPT error was
50/99 (50.5%).

The policy was selected on the same 700-image, known-only validation set where
it accepted 693 cases and made 33 errors
(4.76% accepted error). It reached that result by
selecting the cutoff on validation; this is not an independent test estimate.
The sampled test mix includes held-out classes, so its risk is not directly
comparable to known-only validation risk. Wilson intervals are displayed for
sampled proportions, but do not account for validation threshold selection.

The test sample is a pilot with 25 images per class. A later open-set policy
should be calibrated using separate validation examples from held-out classes
and then evaluated on untouched test images.
