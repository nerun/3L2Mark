# 3L2Mark

3L2Mark is an abbreviation for "LLLMMark" or **Local LLM Benchmark**. One way to test LLMs running on users' home GPUs and compare them objectively across various programming tests.

This benchmark was created because I wanted to evaluate which variant of the Qwen 3.5 9B was the best:

| Model | Note |
| --- | --- |
| MiMo-V2.6-Distill-Qwen-9B | Trained by Xiaomi using proprietary data |
| Ornith-1.5-9B | Diversified proprietary training |
| OxCoder-9B | Trained by Claude Fable 5.1 and GLM 5.3 |
| PentaCoder-9B | Merges Qwopus Coder, MiMo, Ornith, OxCoder, and Qwen3.8 |
| Qwen3.5-9B | Original |
| Qwen3.5-9B-Unloop | Fine-tune trained to remove loops and inefficient reasoning |
| Qwen3.8-9B-Distill | 3.5 trained by 3.8 2.4T A95B |
| Qwopus3.5-9B-v3 | Trained by Claude Opus 4.6 |
| Qwopus3.5-9B-Coder | Optimized for agentic coding, tool calling, and logical reasoning |
| Qwythos-9B-v2 | Uncensored 3.5 trained by Claude Mythos/Fable |
| Swift-1.5-Ornith-9B | Derived from Ornith, efficient reasoning, -33% thinking tokens |
| Triumvirate-9B | Merges Qwopus Coder, MiMo, and Ornith |

So I asked Claude Fable 5.2 to build it... Yes, I know. But who better than an AI to test its smaller siblings?

## Requirements

- Linux only (the script uses `resource` and `/proc`).
- Python 3, standard library only, nothing to install with `pip`. This script was tested with Python 3.14.
- [llama.cpp](https://llama.app/) v1.0.0 or later, serving the model through its OpenAI-compatible API.
- The toolchains below. A missing toolchain only skips the tasks of that language, and the report marks the run as incomplete.

## Install dependencies

Toolchains on Debian:

```bash
sudo apt update && sudo apt install -y default-jdk-headless dotnet10 gcc g++ mono-mcs php-cli
```

C and C++ answers are tested on an AddressSanitizer + UndefinedBehaviorSanitizer build. On Debian, `gcc` and `g++` already pull in `libasan` and `libubsan`; on other distributions install the sanitizer runtimes separately if your compiler package does not include them.

SQL uses Python's built-in `sqlite3` (needs SQLite >= 3.35).

## Usage

Start a [`llama-server`](https://llama.app/), then run:

```sh
python3 codebench.py --help
```

By default the script talks to `http://127.0.0.1:9931`, so start the server on port 9931 (`--port 9931`). To use another host or port, pass `--url`:

```sh
python3 codebench.py --url http://127.0.0.1:8080
```

If you're running more than one execution (`--runs`), and need to interrupt (<kbd>Ctrl</kbd>+<kbd>c</kbd>), when you resume later, you should also enter the total number of runs you were executing:

```sh
python3 codebench.py --runs 3 --resume results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>
```

To add more runs to a finished battery (for example, you ran `--runs 5` and now want 10), do not start a new run: `--compare` only reads the most recent result folder of each model, so a new folder would replace the old one in the report instead of adding to it. Resume the old folder and raise `--runs` to the new total. Only the missing runs (6 to 10) are asked, with new seeds, and the report then evaluates all 10:

```sh
python3 codebench.py --runs 10 --resume results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>
```

Use the same server setup (model, quantization, `-ctk`/`-ctv`, context) and the same options as in the first runs. `--resume` refuses to continue when the model, the server's sampling settings, the seed, `--max-tokens`, `--task-timeout`, `--time-scale`, the system prompt, the loop detection or the C# target differ from the stored run, and prints the differences; add `--force` to continue anyway. A newer llama.cpp build is accepted: every answer records the build that produced it, and the report counts the answers of each build. When the server runs on this machine, the benchmark also records the command that started it (read from `/proc`), so options the server does not report, such as `-ngl`, `-ctk` or speculative decoding, are kept too.

To redo a single answer (for example, one slowed down by something on your machine), list the stored records of a run, remove the ones you want by number, and resume with the same options as the original run:

```sh
python3 codebench.py --records results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>
python3 codebench.py --records results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS> --remove 77
python3 codebench.py --runs 5 --resume results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>
```

`--remove` also takes ranges and lists, such as `34-107` or `3,7,34-107`. All numbers refer to the same listing. `--remove-run` takes the same syntax and deletes every record of the given runs (the k of `--runs`), such as `--remove-run 6` or `--remove-run 6-10`. The previous `results.json` is saved as `results.json.bak`.

When a new version changes only a few tasks, a run made by an older version does not have to be redone from scratch. `--migrate` copies it to a new folder (`<YYYYMMDD-HHMMSS>-v<version>`, e.g. `-v1.1`) without the answers of the changed tasks, leaving the original untouched; resuming the copy asks only those again:

```sh
python3 codebench.py --migrate results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>
python3 codebench.py --runs 5 --resume results/<MODEL FOLDER>/<YYYYMMDD-HHMMSS>-v<version>
```

When finished, use:

```sh
python3 codebench.py --compare
```

All models tested within the `results/` folder will be compared and ranked. The comparison report will be located in `results/comparison.md`, together with a formatted, self-contained copy in `results/comparison.html`. Its last section lists the model files, server settings and benchmark options of every model.

The report calculates the average and standard deviation of each run for each model tested. Therefore, to maintain consistency in your tests, run the same number of times (`--runs`) for each model you are testing.
