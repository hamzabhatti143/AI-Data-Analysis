"""
main.py
AI Data Analysis Assistant — entry point.

Flow:
1. Load CSV dataset
2. Show dataset overview
3. Run statistical analysis
4. Generate a chart
5. Make ONE LLM call (via an Agent + tool) to answer the 3 fixed
   questions and explain the chart in plain language
"""

import os
import asyncio

from decouple import config
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool

from analysis import (
    load_dataset,
    display_dataset_info,
    analyze_dataset,
    get_compact_summary,
    rule_based_answer,
)
from visualization import generate_chart

DATASET_PATH = "dataset.csv"

# Judges will normally swap these three at evaluation time
FIXED_QUESTIONS = [
    "Which product generated the highest sales?",
    "What is the average age of customers?",
    "Which city has the maximum orders?",
]


def build_agent(df):
    """Configure the Gemini-backed Agent with a dataset search tool."""
    api_key = config("GEMINI_API_KEY")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    model = OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client=client)

    @function_tool
    def search_dataset(query: str) -> str:
        """Return a compact statistical summary of the dataset to ground any answer."""
        return get_compact_summary(df)

    agent = Agent(
        name="Data Analysis Assistant",
        instructions=(
            "You are a data analysis assistant. Always call the search_dataset tool "
            "first to get real statistics before answering — never guess or use outside "
            "knowledge. Keep answers short, correct, and easy for a non-technical reader "
            "to understand."
        ),
        model=model,
        tools=[search_dataset],
    )
    return agent


async def run_ai_analysis(agent, questions, chart_description: str) -> str:
    """Single LLM call: answers all fixed questions + explains the chart."""
    prompt = "Answer these questions about the dataset:\n"
    for i, q in enumerate(questions, 1):
        prompt += f"{i}. {q}\n"
    prompt += (
        f"\nA chart was also generated: {chart_description}\n"
        "Give a short 2-3 sentence, plain-language explanation of what the chart shows, "
        "including one approximate number or percentage if relevant.\n\n"
        "Reply in exactly this format:\n"
        "Q1: <answer>\nQ2: <answer>\nQ3: <answer>\nExplanation: <text>"
    )
    result = await Runner.run(starting_agent=agent, input=prompt)
    return result.final_output


def print_key_stats(stats: dict) -> None:
    print("KEY STATISTICS")
    print("-" * 55)
    print(f"Total records: {stats['total_records']}")
    for col, s in stats["numeric_summary"].items():
        print(f"  {col:<15} avg: {s['mean']:<12} max: {s['max']:<10} min: {s['min']}")
    for col, dist in stats["category_distribution"].items():
        top_val = max(dist, key=dist.get)
        print(f"  Most common {col}: {top_val} ({dist[top_val]} occurrences)")
    print("-" * 55 + "\n")


def main():
    # ---- Step 1: Load dataset ----
    if not os.path.exists(DATASET_PATH):
        print(f"Error: '{DATASET_PATH}' not found in the project folder.")
        return

    try:
        df = load_dataset(DATASET_PATH)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    if df.empty:
        print("Error: the dataset is empty.")
        return

    display_dataset_info(df)

    # ---- Step 2: Analyze dataset ----
    stats = analyze_dataset(df)
    print_key_stats(stats)

    # ---- Step 4: Generate chart ----
    try:
        chart_path = generate_chart(df)
        print(f"Chart saved to: {chart_path}\n")
        chart_description = f"a chart saved at '{chart_path}' summarizing category/sales distribution"
    except Exception as e:
        print(f"Chart generation failed: {e}\n")
        chart_description = "no chart could be generated"

    # ---- Step 3 + 5: Answer questions & explain (single LLM call) ----
    try:
        agent = build_agent(df)
        output = asyncio.run(run_ai_analysis(agent, FIXED_QUESTIONS, chart_description))
        print("AI ANALYSIS")
        print("-" * 55)
        print(output)
    except Exception as e:
        print(f"AI analysis failed ({e}). Falling back to rule-based answers:\n")
        for q in FIXED_QUESTIONS:
            print(f"- {q}\n  -> {rule_based_answer(df, q)}")


if __name__ == "__main__":
    main()
