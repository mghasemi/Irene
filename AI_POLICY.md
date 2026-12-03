# Generative AI use policy

This project permits generative-AI assistance and requires that it be disclosed and reviewed.
The policy exists so that contributors, users, and reviewers know what human oversight to expect.

## Principles

1. **A human is accountable for every merged change.** AI tools may draft, refactor, or explain
   code; the person who opens the pull request must understand it and be able to defend it.
2. **Disclose material AI assistance in the pull request.** State the tool and what it did
   (code generation, refactoring, test scaffolding, documentation, copy-editing).
3. **Mathematical claims are human-verified.** Definitions, derivations, and numerical results must
   be checked by a person against the literature or a reference computation — never accepted from a
   model's output.
4. **Tests come with the code.** AI-generated code without tests is not merged.
5. **No undisclosed wholesale generation.** Commits consisting mainly of machine-generated code that
   no maintainer has read are not accepted, from anyone.

## Current disclosure for the maintainer

The maintainer uses **Hermes Agent** (an agent framework running local Qwen-3-family 27B-parameter
models via LM Studio / Ollama) for prose drafting, refactoring, test scaffolding, documentation
examples, and bibliographic verification, and has used **GitHub Copilot's coding agent** on CI
configuration. In every case the output was reviewed, edited, and validated before merge, and the
maintainer takes responsibility for it.

The same disclosure appears in the JOSS manuscript for this package (`paper/paper.md`), so the two
records agree.

## Reporting a concern

If you believe AI assistance has been used in a way that violates this policy — for example,
unreviewed generated code carrying mathematical claims — email **mehdi.ghasemi@gmail.com**.
