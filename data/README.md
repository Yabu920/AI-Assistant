# Toy Python dataset (version 1)

These five fixtures are authored for this repository, without external benchmark
data. `tasks.json` contains disjoint task splits: one demonstration (`add`), two
development tasks (`sum_even`, `reverse_words`), and two held-out test tasks
(`palindrome`, `clamp`). Only demonstrations contain reference implementations.

`tests/visible.json` and `tests/hidden.json` contain separate JSON input/output
cases for every task, including empty inputs, negative numbers, whitespace,
punctuation, and boundaries. Each suite calls a named function with JSON args and
kwargs and checks its JSON return value using trusted Pytest assertions. Each case
gets a fresh worker process. Tasks use visible suites by default; hidden suites
must be selected explicitly by their registered IDs (for example `add.hidden`).

"Hidden" means withheld from generation prompts and candidate execution, not secret
from repository readers. These are tiny smoke-test fixtures, not an unbiased or
comprehensive benchmark. Use `assistant.datasets.load_dataset()` and
`dataset.demonstrations()` to keep references from other splits out of prompts.
The loader rejects duplicate IDs, invalid relationships, and incomplete suite pairs.

Keep private or downloaded datasets in ignored `data/local/`. Record their versions
and provenance separately. Never commit private tasks, model outputs, or credentials.
