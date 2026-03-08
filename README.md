# Repository Structure

## Root `README.md`

The root README.md provides an overview of the repository and instructions for locating milestone documents, notebooks, and submission files.

> Notes:
> All milestone-specific written documents are stored in the `milestone/` directory, while implementation code and analysis are located in the `notebooks/` directory.

## Milestone 1 - Repository Structure

This repository contains all materials related to our implementation for the shared task.  
The project is organized into milestone documents, analysis notebooks, and Kaggle submission files.

```text
.
├── milestone1/
│   ├── COLX_531_progress_report_milestone1_team_WYFY.pdf
│   ├── data_inspection.md
│   └── teamwork_contract.md
│
├── notebooks/
│   ├── data_inspection.ipynb
│   ├── baseline_eval.ipynb
│   ├── evaluation_metric.ipynb
│   ├── data_stats.csv
│   ├── label_dist.csv
│   └── samples.csv
│
├── submissions/
│   ├── week1_dev_predictions.csv
│   └── week1_submission.csv
│
└── README.md
```

---

### `milestone1/`

This folder contains milestone-specific written documents required for Milestone 1.

- `COLX_531_progress_report_milestone1_team_WYFY.pdf`\
The official progress report submitted for Milestone 1, including the task description, dataset analysis, review of background papers, evaluation metrics, the baseline method, and team contributions.

- `data_inspection.md`\
Contains examples of the dataset inputs and outputs, along with brief explanations used in the report.

- `teamwork_contract.md`\
The teamwork contract describing group expectations, collaboration workflow, and communication rules.

---

### `notebooks/`

This folder contains all analysis notebooks and supporting outputs used in the milestone.

- `data_inspection.ipynb`\
Loads the official dataset and displays example samples used in data_inspection.md.

- `baseline_eval.ipynb`\
Implements the Week 1 baseline method for membership prediction.

- `evaluation_metric.ipynb`\
Demonstrates how the official evaluation metrics (e.g., ROC-AUC and TPR@FPR) are computed.

Supporting files generated during analysis:

- `data_stats.csv` – dataset statistics used in the progress report

- `label_dist.csv` – label distribution statistics

- `samples.csv` – example samples extracted from the dataset

---

### `submissions/`

This folder contains prediction files submitted to the Kaggle competition as well as prediction outputs used for evaluation and analysis.

- `week1_dev_predictions.csv`\
Development predictions used for local evaluation.

- `week1_submission.csv`\
Kaggle submission file generated from the baseline model.
