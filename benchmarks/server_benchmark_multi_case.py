#!/usr/bin/env python3

import subprocess
import time
import re
import csv
import os
from datetime import datetime
from statistics import mean

MODEL = "/models/Qwen3.6-27B"

# total runs for each case
RUNS = 4

# skip first N runs
SKIP_FIRST = 1

COMMON_ARGS = [
    "vllm", "bench", "serve",
    "--backend", "vllm",
    "--model", MODEL,
    "--endpoint", "/v1/completions",
    "--host", "localhost",
    "--port", "8000",
    "--dataset-name", "random",
    "--ignore-eos",
]

TEST_CASES = [
    (1024,   1024, 64, 256),
    (4096,   1024, 64, 256),
    (16384,  1024, 64, 256),
    (65536,  1024, 64, 256),
]
#(4096,   1024, 1, 256),
#(4096,   1024, 4, 256),
#(4096,   1024, 16, 256),
#(4096,   1024, 256, 256),


PATTERNS = {
    "successful_requests":
        r"Successful requests:\s+([0-9.]+)",

    "benchmark_duration":
        r"Benchmark duration \(s\):\s+([0-9.]+)",

    "total_input_tokens":
        r"Total input tokens:\s+([0-9.]+)",

    "total_output_tokens":
        r"Total generated tokens:\s+([0-9.]+)",

    "request_throughput":
        r"Request throughput \(req/s\):\s+([0-9.]+)",

    "output_throughput":
        r"Output token throughput \(tok/s\):\s+([0-9.]+)",

    "peak_output_throughput":
        r"Peak output token throughput \(tok/s\):\s+([0-9.]+)",

    "total_token_throughput":
        r"Total token throughput \(tok/s\):\s+([0-9.]+)",

    "mean_ttft_ms":
        r"Mean TTFT \(ms\):\s+([0-9.]+)",

    "median_ttft_ms":
        r"Median TTFT \(ms\):\s+([0-9.]+)",

    "p99_ttft_ms":
        r"P99 TTFT \(ms\):\s+([0-9.]+)",

    "mean_tpot_ms":
        r"Mean TPOT \(ms\):\s+([0-9.]+)",

    "median_tpot_ms":
        r"Median TPOT \(ms\):\s+([0-9.]+)",

    "p99_tpot_ms":
        r"P99 TPOT \(ms\):\s+([0-9.]+)",

    "mean_itl_ms":
        r"Mean ITL \(ms\):\s+([0-9.]+)",

    "median_itl_ms":
        r"Median ITL \(ms\):\s+([0-9.]+)",

    "p99_itl_ms":
        r"P99 ITL \(ms\):\s+([0-9.]+)",
}

CSV_COLUMNS = [
    "Prefill",
    "Decode",
    "Conc",
    "Successful Requests",
    "Benchmark Duration (s)",
    "Total Input Tokens",
    "Total Output Tokens",
    "Req/s",
    "Output tok/s",
    "Peak Output tok/s",
    "Total tok/s",
    "Mean TTFT (ms)",
    "Median TTFT (ms)",
    "P99 TTFT (ms)",
    "Mean TPOT (ms)",
    "Median TPOT (ms)",
    "P99 TPOT (ms)",
    "Mean ITL (ms)",
    "Median ITL (ms)",
    "P99 ITL (ms)",
]


def extract_metrics(output_text):
    result = {}

    for key, pattern in PATTERNS.items():
        match = re.search(
            pattern,
            output_text,
            re.IGNORECASE,
        )

        result[key] = (
            float(match.group(1))
            if match else None
        )

    return result


def format_result(case, metrics):
    input_len, output_len, concurrency, _ = case

    return {
        "Prefill": input_len,
        "Decode": output_len,
        "Conc": concurrency,

        "Successful Requests":
            metrics.get("successful_requests"),

        "Benchmark Duration (s)":
            metrics.get("benchmark_duration"),

        "Total Input Tokens":
            metrics.get("total_input_tokens"),

        "Total Output Tokens":
            metrics.get("total_output_tokens"),

        "Req/s":
            metrics.get("request_throughput"),

        "Output tok/s":
            metrics.get("output_throughput"),

        "Peak Output tok/s":
            metrics.get("peak_output_throughput"),

        "Total tok/s":
            metrics.get("total_token_throughput"),

        "Mean TTFT (ms)":
            metrics.get("mean_ttft_ms"),

        "Median TTFT (ms)":
            metrics.get("median_ttft_ms"),

        "P99 TTFT (ms)":
            metrics.get("p99_ttft_ms"),

        "Mean TPOT (ms)":
            metrics.get("mean_tpot_ms"),

        "Median TPOT (ms)":
            metrics.get("median_tpot_ms"),

        "P99 TPOT (ms)":
            metrics.get("p99_tpot_ms"),

        "Mean ITL (ms)":
            metrics.get("mean_itl_ms"),

        "Median ITL (ms)":
            metrics.get("median_itl_ms"),

        "P99 ITL (ms)":
            metrics.get("p99_itl_ms"),
    }


def append_csv(row, filename):
    file_exists = os.path.exists(filename)

    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=CSV_COLUMNS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def run_once(case, run_id):
    input_len, output_len, concurrency, num_prompts = case

    name = f"{input_len}_{output_len}_c{concurrency}"

    print("=" * 80)
    print(f"Running: {name} | Run {run_id}/{RUNS}")
    print("=" * 80)

    cmd = COMMON_ARGS + [
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--max-concurrency", str(concurrency),
        "--num-prompts", str(num_prompts),
    ]

    print(" ".join(cmd))
    print()

    start_time = time.time()

    process = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    elapsed = time.time() - start_time

    output = process.stdout

    print(output)

    metrics = extract_metrics(output)

    metrics["elapsed_sec"] = round(elapsed, 2)

    return metrics


def average_metrics(results):
    avg_result = {}

    keys = results[0].keys()

    for key in keys:
        values = [
            r[key]
            for r in results
            if isinstance(r.get(key), (int, float))
        ]

        if values:
            avg_result[key] = round(mean(values), 2)

    return avg_result


def run_test_case(case, raw_csv):
    all_runs = []

    for run_id in range(1, RUNS + 1):
        metrics = run_once(case, run_id)

        raw_row = format_result(case, metrics)

        append_csv(raw_row, raw_csv)

        all_runs.append(metrics)

    valid_runs = all_runs[SKIP_FIRST:]

    avg_metrics = average_metrics(valid_runs)

    summary_row = format_result(case, avg_metrics)

    return summary_row


def print_summary(results):
    print()
    print("=" * 80)
    print("Summary")
    print("=" * 80)

    for r in results:
        print(
            f"Prefill={r['Prefill']} "
            f"Decode={r['Decode']} "
            f"Conc={r['Conc']} "
            f"Req/s={r['Req/s']} "
            f"Total tok/s={r['Total tok/s']} "
            f"TTFT={r['Mean TTFT (ms)']}ms"
        )


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    raw_csv = f"raw_runs_{timestamp}.csv"
    summary_csv = f"summary_{timestamp}.csv"

    all_summary = []

    print()
    print(f"RUNS={RUNS}")
    print(f"SKIP_FIRST={SKIP_FIRST}")
    print()

    for case in TEST_CASES:
        try:
            summary_row = run_test_case(
                case,
                raw_csv,
            )

            append_csv(
                summary_row,
                summary_csv,
            )

            all_summary.append(summary_row)

        except Exception as e:
            print(f"ERROR: {e}")

    print_summary(all_summary)

    print()
    print(f"Raw CSV: {raw_csv}")
    print(f"Summary CSV: {summary_csv}")


if __name__ == "__main__":
    main()