# Checklist item 1 counterexample datasets

Datasets used for the item-1 counterexample in `notes/checklist_counterexamples.md`.
Rows were removed at random from `original/sports datasets.csv` with seed 42, exactly as in
`reproduction/run_checklist_counterexamples.py`.

| File | Rows | Change |
|---|---|---|
| `棒球少6人_1428筆.csv` | 1,428 | 6 baseball rows removed (public file has 328 baseball rows; the paper's split counts give 322) |
| `每種少10%_1290筆.csv` | 1,290 | 10% of every sport removed (football 54, track & field 40, baseball 33, swimming 11, badminton 6) |
| `被拿掉的資料清單.csv` | 150 | Which rows were removed in each scenario: row number in the original file (1 = first data row, header not counted) and sport |
