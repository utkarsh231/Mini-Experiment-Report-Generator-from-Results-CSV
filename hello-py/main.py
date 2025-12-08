import asyncio
import json
import csv
import statistics
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from typing import Any, Callable, TypedDict

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolUnionParam


class PythonExpressionToolResult(TypedDict):
    result: Any
    error: str | None


class SubmitAnswerToolResult(TypedDict):
    answer: Any
    submitted: bool


def python_expression_tool(expression: str) -> PythonExpressionToolResult:
    """
    Tool that evaluates Python expressions using exec.
    Use print(...) to emit output; stdout will be captured and returned.
    """
    try:
        namespace = {}
        stdout = StringIO()
        with redirect_stdout(stdout):
            exec(expression, namespace, namespace)
        return {"result": stdout.getvalue(), "error": None}
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return {"result": None, "error": str(e)}


def submit_answer_tool(answer: Any) -> SubmitAnswerToolResult:
    """
    Tool for submitting the final answer.
    """
    return {"answer": answer, "submitted": True}


# === Grading Helpers ===
def approx_equal(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def load_results(path: str = "results.csv") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "model": r["model"],
                    "lr": float(r["lr"]),
                    "weight_decay": float(r["weight_decay"]),
                    "val_auc": float(r["val_auc"]),
                }
            )
    return rows


def aggregate_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for r in rows:
        key = (r["model"], r["lr"], r["weight_decay"])
        grouped[key].append(r["val_auc"])

    configs: list[dict[str, Any]] = []
    for (model, lr, wd), vals in grouped.items():
        num_runs = len(vals)
        mean_val_auc = sum(vals) / num_runs
        # population standard deviation is fine here
        std_val_auc = statistics.pstdev(vals) if num_runs > 1 else 0.0
        configs.append(
            {
                "model": model,
                "lr": lr,
                "weight_decay": wd,
                "num_runs": num_runs,
                "mean_val_auc": mean_val_auc,
                "std_val_auc": std_val_auc,
            }
        )
    return configs


def split_stable_unstable(
    configs: list[dict[str, Any]],
    min_runs: int = 3,
    max_std: float = 0.01,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    stable: list[dict[str, Any]] = []
    unstable: list[dict[str, Any]] = []
    for cfg in configs:
        if cfg["num_runs"] >= min_runs and cfg["std_val_auc"] <= max_std:
            stable.append(cfg)
        else:
            unstable.append(cfg)
    return stable, unstable


def sort_stable_configs(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Sort by mean_val_auc desc, then lr desc, then weight_decay asc
    return sorted(
        configs,
        key=lambda c: (c["mean_val_auc"], c["lr"], -c["weight_decay"]),
        reverse=True,
    )


def compare_config(pred: dict[str, Any], gold: dict[str, Any]) -> bool:
    try:
        if pred.get("model") != gold["model"]:
            return False
        if not approx_equal(float(pred.get("lr")), gold["lr"]):
            return False
        if not approx_equal(float(pred.get("weight_decay")), gold["weight_decay"]):
            return False
        if not approx_equal(float(pred.get("mean_val_auc")), gold["mean_val_auc"]):
            return False
        if not approx_equal(float(pred.get("std_val_auc")), gold["std_val_auc"]):
            return False
        if int(pred.get("num_runs")) != gold["num_runs"]:
            return False
    except Exception:
        return False
    return True


def grade_result(result: Any) -> tuple[bool, str]:
    """
    Grade the model's submitted answer.

    Returns (passed, message).
    """
    if result is None:
        return False, "No answer was submitted."
    if not isinstance(result, dict):
        return False, "Submitted answer must be a JSON object."

    if "best_config" not in result or "unstable_configs" not in result:
        return False, "Missing required keys: best_config, unstable_configs."

    best_pred = result["best_config"]
    unstable_pred = result["unstable_configs"]

    if not isinstance(best_pred, dict):
        return False, "best_config must be an object."
    if not isinstance(unstable_pred, list):
        return False, "unstable_configs must be a list."

    # Load and aggregate gold stats from the CSV
    rows = load_results("results.csv")
    configs = aggregate_stats(rows)
    stable, unstable = split_stable_unstable(configs)

    if not stable:
        return False, "No stable configurations exist in the gold data."

    stable_sorted = sort_stable_configs(stable)
    gold_best = stable_sorted[0]
    # DEBUG: print gold and predicted best configs for inspection
    #print("\n[DEBUG] Gold best stable config:", gold_best)
    #print("[DEBUG] Submitted best_config:", best_pred)

    #Check best_config matches the best stable config
    if not compare_config(best_pred, gold_best):
        return False, "best_config does not match the gold best stable configuration."

    # Check unstable_configs as a set (order-insensitive)
    def cfg_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
        return (cfg["model"], float(cfg["lr"]), float(cfg["weight_decay"]))

    gold_unstable_keys = {cfg_key(cfg) for cfg in unstable}
    pred_unstable_keys = set()
    for cfg in unstable_pred:
        if not isinstance(cfg, dict):
            return False, "Each entry in unstable_configs must be an object."
        try:
            pred_unstable_keys.add(cfg_key(cfg))
        except Exception:
            return False, "Invalid values in unstable_configs."

    if gold_unstable_keys != pred_unstable_keys:
        return False, "unstable_configs do not match the gold unstable configurations."

    #print("[DEBUG] Grading succeeded for this answer.")
    return True, "Success."


async def run_agent_loop(
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    max_steps: int = 20,
    model: str = "claude-3-5-haiku-latest",
    verbose: bool = True,
) -> Any | None:
    """
    Runs an agent loop with the given prompt and tools.

    Args:
        prompt: The initial prompt for the agent
        tools: List of tool definitions for Anthropic API
        tool_handlers: Dictionary mapping tool names to their handler functions
        max_steps: Maximum number of steps before stopping (default 5)
        model: The Anthropic model to use
        verbose: Whether to print detailed output (default True)

    Returns:
        The submitted answer if submit_answer was called, otherwise None
    """
    client = AsyncAnthropic()
    messages: list[MessageParam] = [{"role": "user", "content": prompt}]

    for step in range(max_steps):
        if verbose:
            print(f"\n=== Step {step + 1}/{max_steps} ===")

        response = await client.messages.create(
            model=model, max_tokens=1000, tools=tools, messages=messages
        )

        # Track if we need to continue
        has_tool_use = False
        tool_results = []
        submitted_answer = None

        # Process the response
        for content in response.content:
            if content.type == "text":
                if verbose:
                    print(f"Assistant: {content.text}")
            elif content.type == "tool_use":
                has_tool_use = True
                tool_name = content.name

                if tool_name in tool_handlers:
                    if verbose:
                        print(f"Using tool: {tool_name}")

                    # Extract arguments based on tool
                    handler = tool_handlers[tool_name]
                    tool_input = content.input

                    # Call the appropriate tool handler
                    if tool_name == "python_expression":
                        assert (
                            isinstance(tool_input, dict) and "expression" in tool_input
                        )
                        if verbose:
                            print("\nInput:")
                            print("```")
                            for line in tool_input["expression"].split("\n"):
                                print(f"{line}")
                            print("```")
                        result = handler(tool_input["expression"])
                        if verbose:
                            print("\nOutput:")
                            print("```")
                            print(result)
                            print("```")
                    elif tool_name == "submit_answer":
                        assert isinstance(tool_input, dict) and "answer" in tool_input
                        result = handler(tool_input["answer"])
                        submitted_answer = result["answer"]
                    else:
                        # Generic handler call
                        result = (
                            handler(**tool_input)
                            if isinstance(tool_input, dict)
                            else handler(tool_input)
                        )

                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": content.id,
                            "content": json.dumps(result),
                        }
                    )

        # If we have tool uses, add them to the conversation
        if has_tool_use:
            messages.append({"role": "assistant", "content": response.content})

            messages.append({"role": "user", "content": tool_results})

            # If an answer was submitted, return it
            if submitted_answer is not None:
                if verbose:
                    print(f"\nAgent submitted answer: {submitted_answer}")
                return submitted_answer
        else:
            # No tool use, conversation might be complete
            if verbose:
                print("\nNo tool use in response, ending loop.")
            break

    if verbose:
        print(f"\nReached maximum steps ({max_steps}) without submitting answer.")
    return None


async def run_single_test(
    run_id: int,
    num_runs: int,
    prompt: str,
    tools: list[ToolUnionParam],
    tool_handlers: dict[str, Callable[..., Any]],
    verbose: bool = False,
) -> tuple[int, bool, Any]:
    if verbose:
        print(f"\n\n{'=' * 20} RUN {run_id}/{num_runs} {'=' * 20}")

    result = await run_agent_loop(
        prompt=prompt,
        tools=tools,
        tool_handlers=tool_handlers,
        max_steps=5,
        verbose=verbose,
    )

    success, reason = grade_result(result)

    if success:
        print(f"✓ Run {run_id}: SUCCESS")
    else:
        print(f"✗ Run {run_id}: FAILURE - {reason}")

    return run_id, success, result


async def main(concurrent: bool = True):
    tools: list[ToolUnionParam] = [
        {
            "name": "python_expression",
            "description": "Evaluates a Python expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Will be passed to exec(). Use print() to output something. Returns stdout. ",
                    }
                },
                "required": ["expression"],
            },
        },
        {
            "name": "submit_answer",
            "description": "Submit the final answer",
            "input_schema": {
                "type": "object",
                "properties": {"answer": {"description": "The final answer to submit"}},
                "required": ["answer"],
            },
        },
    ]

    tool_handlers = {
        "python_expression": python_expression_tool,
        "submit_answer": submit_answer_tool,
    }

    # Run the test 10 times and track success rate
    num_runs = 10
    prompt = """
        You are an ML engineer analyzing experiment results.

        You have access to a CSV file called `results.csv` in the current directory
        with columns:

        - `run_id` (unique identifier of a run)
        - `model` (model name, e.g. "logreg", "rf", "xgb")
        - `seed` (random seed)
        - `lr` (learning rate, float)
        - `weight_decay` (weight decay / L2 regularization, float)
        - `val_auc` (validation ROC-AUC for that run, float)

        Multiple rows share the same combination `(model, lr, weight_decay)` but differ by `seed`.

        Your task:

        1. Read `results.csv`.
        2. Group the rows by the combination `(model, lr, weight_decay)`.
        3. For each group, compute:
           - `num_runs`: the number of runs for that configuration
           - `mean_val_auc`: the mean of `val_auc` across all its runs
           - `std_val_auc`: the standard deviation of `val_auc` across all its runs
        4. Define a configuration as **stable** if:
           - `num_runs` is at least 3, and
           - `std_val_auc` is less than or equal to 0.01.
        5. Split configurations into:
           - stable configurations
           - unstable configurations (those that do not meet the stability criteria).
        6. Among the **stable** configurations, rank them:
           - first by `mean_val_auc` (higher is better)
           - then by `lr` (higher is better)
           - then by `weight_decay` (lower is better).
        7. Construct the following JSON object:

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

        Requirements:

        - `mean_val_auc`, `std_val_auc`, and `num_runs` for each configuration must be computed from all runs
          sharing that `(model, lr, weight_decay)`.
        - Only **stable** configurations (as defined above) should be considered when choosing `best_config`.
        - All unstable configurations must appear in `unstable_configs`.
        - You MUST use the `python_expression` tool to run Python code that:
          - reads `results.csv` (e.g. using the built-in `csv` module),
          - performs the grouping, aggregation, and stability checks,
          - builds the final Python dictionary.
        - When you have the final Python dictionary, call the `submit_answer` tool with it
          as the value of the `answer` field.

        Only submit the answer via the `submit_answer` tool; do not try to print the JSON
        directly in your messages.
        """.strip()

    execution_mode = "concurrently" if concurrent else "sequentially"
    print(f"Running {num_runs} test iterations {execution_mode}...")
    print("=" * 60)

    # Create all test coroutines
    tasks = [
        run_single_test(
            run_id=i + 1,
            num_runs=num_runs,
            prompt=prompt,
            tools=tools,
            tool_handlers=tool_handlers,
            verbose=False,
        )
        for i in range(num_runs)
    ]

    # Run concurrently or sequentially based on the flag
    if concurrent:
        # Process results as they complete
        results = []
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
    else:
        # Run sequentially by awaiting each task in order
        results = []
        for task in tasks:
            result = await task
            results.append(result)

    # Count successes
    successes = sum(1 for _, success, _ in results if success)

    # Calculate and display pass rate
    pass_rate = (successes / num_runs) * 100
    print(f"\n{'=' * 60}")
    print("Test Results:")
    print(f"  Passed: {successes}/{num_runs}")
    print(f"  Failed: {num_runs - successes}/{num_runs}")
    print(f"  Pass Rate: {pass_rate:.1f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    # Set to True for concurrent execution, False for sequential execution
    asyncio.run(main(concurrent=False))
