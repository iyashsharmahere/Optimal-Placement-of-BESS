# 10-minute judge demo script

1. **Overview (1 min).** Point at the SYNTHETIC-data warning, the coverage card and the
   "Analysis status" badge — then Optimise → Run, so judges see the computation happen.
   Tip: for a fast run use the *Synthetic 15-bus test feeder* on the Network page and
   ratings "0.75" / durations "2, 4" (~20–40 s).
2. **Results (2 min).** Schedule tab: charging in cheap hours, discharge at the evening
   peak, SOC inside limits. Voltages tab: the battery never creates new sub-0.95 pu
   bus-hours (hard constraint). Trade-offs tab: best-loss ≠ best-NPV — say this out loud.
3. **The killer demo — new data (3 min).** Dataset page → download the CSV → multiply the
   demand column by 1.2 in Excel → re-upload → map columns → validate → replace →
   Optimise → Run. The numbers and possibly the recommended bus change. Nothing was
   edited in the code.
4. **Network change (1 min).** Network page → edit a line's R (e.g. ×5) → apply → re-run.
   Losses and voltages move; the recommendation can move too.
5. **Scenario testing (1 min).** Demand +20% → run → side-by-side table, both cases kept
   separately with their own fingerprints.
6. **Forecasting (1 min).** Train → model beats persistence (MAE/RMSE) → point at the
   data-version / model-version strings and the "dataset changed" warning logic.
7. **Export (30 s).** Download the zip: report, candidates, schedule, summary, data label.

Anti-fraud talking points if challenged: no hard-coded answer (test_case2 proves inputs
change outputs), losses come from pandapower not formulas-of-demand (test_power_balance),
rejection reasons are shown per candidate, and every price is a labelled assumption.
