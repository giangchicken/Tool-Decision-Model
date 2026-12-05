"""
ops — the core logic of the data layer, one module per operation.

Each module holds pure functions (no class, no state) so an operation can be read, tested,
and maintained in isolation. BaseToolDataset (src/data/base_dataset.py) is a thin orchestrator
that holds the records + tokenizer and delegates to these functions. Every operation module
except `labels` also carries its own argparse CLI (`python3 src/data/ops/<name>.py`) — the
former standalone src/data/*.py scripts fold into the module that owns their logic.

  labels     label_of / catalog / label_distribution / index_for_join / parse_tools / norm / common_prefix_len
  split      tool-stratified train/eval split            (CLI: ops/split.py)
  augment    tool-name diversification                   (CLI: ops/augment.py)
  assemble   base + synthetic corpus assembly            (CLI: ops/assemble.py)
  multitool  synthetic multitool compile + validation    (CLI: ops/multitool.py)
  tokens     chat-template texts / response region / stop ids / token-length audit (CLI: ops/tokens.py)
"""
