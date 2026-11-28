"""Price valuation pipeline — Oussama Hamdaoui.

Turns structural house attributes and the CNN visual-condition score into a
market-price estimate, and evaluates it once on a sealed test set.

    structural_rf.py       Task 1  Random Forest on structural features
    visual_integration.py  Task 2  CNN visual score joined to the structural data
    price_regression.py    Task 3  Linear Regression for the final price
    price_evaluate.py      Task 4  one-time test evaluation, bootstrap, figures
    run_pipeline.py        runs Tasks 1 -> 4 in order
    data.py / features.py / metrics.py   shared, torch-free helpers

Report: docs/price_valuation/README.md
"""
