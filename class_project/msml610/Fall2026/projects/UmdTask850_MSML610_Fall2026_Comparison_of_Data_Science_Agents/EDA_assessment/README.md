# EDA assessment

Grading of how well three AI tools perform exploratory data analysis (EDA), by
Rithvik Kommareddy. The notebook that produces the outputs is `UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents.EDA.ipynb` in the
project directory (kernel: "Python (PandasAI)"); `Grading.pdf` holds all the
EDA outputs and the grading.

Each tool got the prompt "Perform Exploratory Data Analysis" on four datasets:
Heart Disease (Cleveland), Heart Disease (combined), NYC Yellow Taxi and Amazon
product reviews.

## Rubric (1 point each)

- Basic statistics: mean, range and label distribution
- Groups by target: groups the data by the label
- Missing values: reports missing values per feature
- Concise: avoids redundant or useless information
- Easy to read: e.g. clearly labeled tables
- Useful graphs: graphs a human would find useful
- Appropriate graphs: the right type of graph for the data
- Easy to read graphs: complete labels, sensible scales, no clutter
- Manually reproducible: displays, returns or saves its code
- Internally reproducible: picks the same statistics and graphs when prompted again

## Grades

| Criterion | PandasAI | Jupyter AI | ChatGPT Advanced Data Analysis |
|---|---|---|---|
| Basic statistics | 1 | 1 | 1 |
| Groups by target | 0.5 | 0.5 | 1 |
| Missing values | 1 | 1 | 1.5 (bonus: flags 0s that may be filler values) |
| Concise | 0.5 | 0 | 0 |
| Easy to read | 1 | 1 | 1 |
| Useful graphs | 1 | 1 | 1 |
| Appropriate graphs | 1 | 1 | 1 |
| Easy to read graphs | 1 | 1 | 0.75 |
| Manually reproducible | 1 | 1 | 0.75 |
| Internally reproducible | 0 | 1 | 1 |
| **Total** | **8 / 10** | **8.5 / 10** | **9 / 10** |

## Notes

- PandasAI needed extra prompting to generate graphs, and its code is not
  placed in a notebook cell, which makes it harder to work with.
- Jupyter AI never sees the data, so its code cannot account for the specific
  features; its generated cell contains markdown that must be commented out
  before running (always in the same format, so this can be automated).
- ChatGPT Advanced Data Analysis runs in a browser, not a notebook, and a paid
  account is needed for the full analysis. It also analyzed the review text
  (word frequency, sentiment) and suggested preprocessing. Much of its extra
  length comes from explaining concepts a data scientist already knows.

"Manually reproducible" here means the tool shows its code. This differs from
the code-reproducibility score in the main experiments (`results/rubric.csv`),
which checks whether the code re-runs on its own and re-creates the same
predictions.
