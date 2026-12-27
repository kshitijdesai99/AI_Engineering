# Agents for code execution and document search

I built two agents. One runs Python to solve maths problems and draw charts. The other searches 37 physics documents and cites the page behind each answer.

| Project | Example task | How to check the result |
| --- | --- | --- |
| [Code execution](project1/README.md) | Calculate a total or plot a trend | Inspect the Python output and tool calls |
| [Document search](project2/README.md) | Find a fact in a document | Compare the cited page with the expected source |

## Local setup

From the repository root, use Python 3.12 or later and run `uv sync`. Activate the environment with `source .venv/bin/activate`. Open the relevant project folder and follow its guide for credentials, dependencies and evaluation commands.
