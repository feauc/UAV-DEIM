# Contributing

Please describe the behavior, operating system, Python version and exact configuration in issues. Remove account names, tokens and private paths from logs. Keep images and checkpoints out of issues and pull requests unless you have permission to share them.

Run `python -m unittest discover -s tests -v` before submitting a pull request. Include a regression test for a bug fix. Keep the published configurations stable. Place experiments under distinct configuration and output names and state the dataset split, input size, checkpoint rule and metric when reporting a result.

Format new Python files with Black using the settings in `pyproject.toml`. Preserve upstream notices and document changes to the vendored evaluator.
