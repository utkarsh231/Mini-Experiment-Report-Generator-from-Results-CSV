Here’s a short, copy-paste-able README.md that explains what you did, what the code does, and the results.

# Mini Experiment Report Generator from Results CSV

This repo contains a small task built on top of the [`hello-py`](https://github.com/mati-aichamp/hello-py) starter.  
The task simulates a common ML-engineer workflow: analyzing experiment logs from a CSV file and picking the best *stable* model configuration.

---

## What I Changed Compared to `hello-py`

Starting from the original `hello-py` repo, I:

1. **Replaced the original math task** with an ML experiment analysis task.
2. **Added grading helpers** in `hello-py/main.py`:
   - `load_results`, `aggregate_stats`, `split_stable_unstable`, `sort_stable_configs`, `compare_config`, `grade_result`.
3. **Added a `results.csv` file** in the `hello-py` directory with multiple runs per model/hyperparameter setting.
4. **Updated the prompt** in `main.py` so the model:
   - Reads `results.csv` via the `python_expression` tool,
   - Aggregates and analyzes the results,
   - Uses `submit_answer` to send back a structured JSON.
5. **Replaced simple equality grading** with a proper grading function that recomputes the “gold” answer from the CSV and checks the model’s JSON output.

---

## What the Task Asks the Model To Do

The model is told there is a `results.csv` file with columns:

- `run_id`
- `model`
- `seed`
- `lr`
- `weight_decay`
- `val_auc`

The model must:

1. **Group runs into configurations** by `(model, lr, weight_decay)`.
2. **Compute per-config stats**:
   - `num_runs` (how many seeds),
   - `mean_val_auc`,
   - `std_val_auc` (standard deviation of `val_auc`).
3. **Define stability**:
   - A configuration is **stable** if:
     - `num_runs >= 3`, and  
     - `std_val_auc <= 0.01`.
   - Otherwise it is **unstable**.
4. **Choose the best stable configuration**:
   - Among *stable* configs only, rank by:
     1. higher `mean_val_auc`,
     2. then higher `lr`,
     3. then lower `weight_decay`.
5. **Return a JSON object** via `submit_answer`:

   ```json
   {
     "best_config": {
       "model": "...",
       "lr": ...,
       "weight_decay": ...,
       "mean_val_auc": ...,
       "std_val_auc": ...,
       "num_runs": ...
     },
     "unstable_configs": [
       {
         "model": "...",
         "lr": ...,
         "weight_decay": ...,
         "mean_val_auc": ...,
         "std_val_auc": ...,
         "num_runs": ...
       }
     ]
   }


---

## How Grading Works

Grading is handled entirely in main.py by grade_result(result):
1.	It reads results.csv and recomputes:
	- num_runs, mean_val_auc, std_val_auc for every config.
2.	It splits configs into:
	- stable (same rules as in the prompt),
	- unstable.
3.	It sorts stable configs and identifies the gold best stable config.
4.	It checks:
	- result["best_config"] matches the gold best config (with small float tolerances),
	- result["unstable_configs"] contains exactly the unstable configs (order-insensitive).
5.	It returns (True, "Success.") or (False, "<reason>").

Each run prints either:
	- Run k: SUCCESS, or
	- Run k: FAILURE - <reason>,

and at the end prints a pass rate over all runs.

---

## Tools Used by the Model

Two tools are available:
- python_expression
Runs arbitrary Python code with exec(...).
The model uses this to:
- open and read results.csv,
- compute aggregates and stability,
- build the final answer dictionary.
- submit_answer
Used to submit the final JSON object for grading.

---

## How to Run

From the repo root:
```text
	cd hello-py
	uv sync               # install dependencies (once)
	export ANTHROPIC_API_KEY="sk-ant-..."  # set your key
	uv run main.py
```

By default, this will:
- Run the task 10 times (sequentially),
- Print success/failure for each run,
- Print an overall pass rate at the end.

---

## Results

With claude-3-5-haiku-latest as the base model:
- The model often fails by picking the wrong best_config (e.g., a lower-AUC but “looks nice” configuration), or by mishandling stability logic.
- It sometimes succeeds, correctly:
- filtering unstable configs,
- ranking stable ones by mean AUC and tie-breakers,
- 	and returning the correct JSON.

Empirically, this gives a pass rate of roughly ~10-30% over 10 runs, which fits the desired 10–40% band for this kind of evaluation / RL-style task.

