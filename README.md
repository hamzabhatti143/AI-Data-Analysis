# AI Data Analysis Assistant (Track A – Explorer)

A simple AI-powered assistant that loads a CSV dataset, analyzes it, answers
fixed natural-language questions, generates a chart, and explains the result
in plain language.

## Project Structure

```
project/
├── main.py            # Entry point — runs the full pipeline
├── analysis.py         # CSV loading, stats, and rule-based fallback answers
├── visualization.py    # Chart generation
├── dataset.csv          # Sample e-commerce dataset (150 rows)
├── requirements.txt
├── README.md
├── .env.example
└── charts/             # Generated chart output (chart.png)
```

## Dataset

`dataset.csv` is a synthetic e-commerce order dataset with columns:

| Column       | Description                          |
|--------------|---------------------------------------|
| OrderID      | Unique order identifier               |
| Product      | Product name                          |
| Category     | Product category                      |
| City         | Customer's city (Pakistan)            |
| CustomerAge  | Age of the customer                   |
| Quantity     | Units ordered                         |
| Sales        | Order value (PKR)                     |
| OrderDate    | Order date                             |

You can replace `dataset.csv` with any other CSV — the code adapts (falls
back to the first categorical/numeric column it finds) if the exact
`Category`/`Sales`/`City` columns aren't present.

## Setup

1. Create a virtual environment (optional but recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Add your Gemini API key:
   ```bash
   cp .env.example .env
   # then edit .env and paste your key:
   # GEMINI_API_KEY=your_actual_key
   ```
   Get a free key from https://aistudio.google.com/apikey

4. Run:
   ```bash
   python3 main.py
   ```

## How It Works

1. **Load Dataset** (`analysis.load_dataset`) — reads the CSV and prints
   rows, columns, column names, data types, and missing values.
2. **Analyze Dataset** (`analysis.analyze_dataset`) — computes totals,
   averages, max/min, and category distributions using pandas.
3. **Answer Questions + Explain Chart (1 LLM call)** — a single Agent
   (Gemini, via the OpenAI Agents SDK) is given a `search_dataset` tool
   that returns a compact statistical summary (not the raw dataset, to
   keep the prompt small and cheap). The agent uses it to answer the 3
   fixed questions and explain the chart, all in one `Runner.run()` call.
4. **Generate Chart** (`visualization.generate_chart`) — builds a bar
   chart (Total Sales by Category, or the best available fallback chart)
   with a title, axis labels, colors, and value labels, saved to
   `charts/chart.png`.
5. **Explain the Result** — included in the same LLM response as the
   question answers (see step 3).

If the LLM call fails for any reason (no internet, missing/invalid API
key, quota, etc.), the program automatically falls back to
`analysis.rule_based_answer()`, which answers the same 3 fixed questions
using pure pandas logic — so the program never crashes and always produces
an answer.

## Fixed Questions (edit in `main.py` → `FIXED_QUESTIONS`)

1. Which product generated the highest sales?
2. What is the average age of customers?
3. Which city has the maximum orders?

## Notes for Evaluation

- Only **one** LLM API call is made per run (as allowed by the rules).
- The LLM tool returns a compact `describe()` + `value_counts()` summary
  instead of the full dataset, to avoid unnecessary token/API cost.
- All analysis logic (steps 1, 2, 4) works with pure Python/pandas and
  does not depend on the LLM at all — only step 3/5 (question answering
  and explanation) uses the API, with a rule-based fallback if it fails.
