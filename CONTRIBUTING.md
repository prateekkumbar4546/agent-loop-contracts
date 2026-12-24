# Contributing

Thanks for looking. This project is small on purpose: standard library
only, no network calls, no framework lock-in. Please keep it that way.

## Running tests

```bash
python3 -m unittest discover -s tests
python3 -m agent_loop_contracts demo
python3 -m agent_loop_contracts bench
```

## Ground rules

- New behaviour needs a test. Bug fixes need a test that fails without
  the fix.
- Benchmark claims must be reproducible from the code in this repo.
  Synthetic results must be labelled synthetic wherever they are quoted.
- Contracts fail closed. A predicate that raises is a violation, never a
  pass. Please do not weaken that.
- Keep the public API small. A new contract factory should earn its place
  by covering a rule teams actually write.
- Plain hyphens in prose, not em dashes. Short sentences. Say what the
  code does and what it does not do.

## Good first contributions

- A contract factory for a rule you write in your own agent.
- A harder seeded fault for the benchmark, with the harm condition stated
  plainly.
- An adapter example for an agent framework, kept in `examples/` so the
  core stays dependency free.
