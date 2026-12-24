# Phase 3: evaluation

**Status: NOT RUN.** It needs the weights from phase 2.

## What I did
`scripts/evaluate.py` reports mAP50, mAP50-95, precision and recall per class, and CPU latency.
On val it also counts errors and saves pictures of the 20 worst images to `runs/errors/<name>/`.

| Error | Meaning |
|---|---|
| wrong class | Found the fruit (IoU at least 0.5) but gave the wrong condition |
| missed | No prediction on a labelled fruit |
| false alarm | Prediction with no matching label. Check the picture: it may be a real fruit nobody labelled |

## Why
- **Val is used for every choice, test for one final number.** Choosing by test score makes that score too
  optimistic. The script needs `--final-test` and refuses to run on test twice.
- **No error analysis on test,** so test mistakes can't influence later changes.
- **Precision and recall** are reported at the confidence with the best average F1. The error counts use 0.25,
  the app's default, so the two can differ.
- **Latency** covers padding and inference on CPU, as in the app: median and 95th percentile of 50 runs.

## Results

| Run | mAP50 | mAP50-95 | CPU median |
|---|---|---|---|
| baseline | NOT RUN | NOT RUN | NOT RUN |
| small_416 | NOT RUN | NOT RUN | NOT RUN |
| gentle_colour | NOT RUN | NOT RUN | NOT RUN |
| **final, test set** | NOT RUN | NOT RUN | NOT RUN |

## Checked
The script ran from start to finish on random, untrained weights to prove that it works. Those numbers
mean nothing and were deleted. The matching rules and the test-set guard have unit tests.

## What you need to do
1. Run the notebook. It calls this script for each experiment.
2. Look at the error pictures and write down what goes wrong and why.
3. Choose a model on val. With 72 val images, gaps of a few points can be noise.
4. Run the final test once, then fill in the table here and in the README.
5. Measure latency on the machine you deploy to:
   `python scripts/evaluate.py --weights models/best.pt --name chosen`
