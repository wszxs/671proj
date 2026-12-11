# Choosing when to continue, return, or explore

This SI 671 project uses KuaiRand-1K short-video logs to ask whether recent viewing feedback helps predict a long view and choose the next video's topic. We compare three choices on tab 1 of the app: continue the current topic, return to another recently seen topic, or explore a topic absent from recent history.

## Try the offline dashboard

Download [replay.html](results/demo/replay.html) using GitHub's **Download raw file** button, then open the saved file in a browser. The replay includes eight real test sessions and runs offline.

Start with **Win example**. Compare the **Model pick** and **Rule pick** badges, then click **Reveal feedback** to see how long the user watched each video. Switch to **Loss example** to see a group where the fixed rule picked the video with a long view.

## Main results

- **Prediction.** Across 1,405,901 standard test exposures, adding recent feedback to the static LightGBM model raised ROC-AUC from 0.63168 to 0.73462. [Prediction metrics](results/final/primary_test_metrics.csv)
- **Direction selection.** Across 172,102 eligible test groups, the model's top pick had a recorded long view in 37.77% of groups. A rule that picked a direction in a fixed order and used the same model within that direction reached 31.59%. The paired difference was 6.19 percentage points (95% interval 5.80 to 6.58). These rates describe videos already shown in the log. [Policy comparisons and sensitivity checks](results/final/sensitivity_summary.csv)

## Run the tests

From the repository root, use Python 3.10 to install the dependencies and run the tests on synthetic data.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The [experiment scripts](scripts/) cover data preparation, feature construction, model training, and evaluation. The [results directory](results/) contains the exported tables and replay. Rebuilding the experiments requires the KuaiRand-1K data locally.
