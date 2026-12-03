# Support

## Where to ask

- **Bugs and unexpected behaviour** → [open an issue](https://github.com/mghasemi/Irene/issues/new?template=bug_report.md) using the bug template. Please include the version (`python -c "import Irene; print(Irene.__version__)"`), the solver and backend you used, and a minimal reproducing example.
- **Feature requests and API questions** → [open an issue](https://github.com/mghasemi/Irene/issues/new?template=feature_request.md), or start a thread in [Discussions](https://github.com/mghasemi/Irene/discussions) if the question is open-ended.
- **Usage questions** → Discussions is preferred over issues, so the answer stays searchable.

## Response expectations

Irene is maintained by a single developer alongside research work. Best effort: initial response to
issues within roughly two weeks. Bug reports with a minimal reproducer are answered fastest.

## What to include in a bug report

1. Irene version, Python version, operating system.
2. Which relaxation family (`sos`, `sonc`, `hybrid`) and solver (`cvxpy`, `legacy`, `clarabel`,
   `scs`, `osqp`).
3. The symbolic backend (`IRENE_SYMBOLIC_BACKEND=symengine|sympy|auto`) if you set it.
4. The smallest program that reproduces the problem — for optimization results, the polynomial and
   constraints, not the full research model.
5. The full traceback, or the unexpected `status` / `value` you observed.

## Security

Please do not open a public issue for a security problem. Email **mehdi.ghasemi@gmail.com** directly.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Participation is governed by
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). AI-assistance rules are in [AI_POLICY.md](AI_POLICY.md).
