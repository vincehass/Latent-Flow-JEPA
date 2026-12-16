"""External proposal priors for E3 (decision D-3).

`llm` is deliberately **not** re-exported here: it imports `transformers` lazily but its spec
loader is useful without it, and a package-level import would make `latentflow.priors` unusable
wherever the optional `prior` dependency group is not installed.
"""
