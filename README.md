# GenAI Systems

Agent security, GenAI platform, and retrieval projects with runnable code and tests.

## Projects

### [Agent Sandbox](agent-sandbox/)

A coding agent that builds and tests untrusted pull requests, contained.

- PR code runs in gVisor with no network interface, a read-only system, and resource limits
- A default-deny policy checks every action, and an egress proxy holds the credentials
- 49 attacks, each run with its defense on (must fail) and off (must succeed)

The model is a script that obeys every injected instruction. There is no microVM backend and no outside security review.

### [Sovereign Agent Platform](sovereign-agent-platform/)

A local-first workflow platform for AI-assisted operations.

- Services for chat ingress, model routing, orchestration, ingestion, and policy checks
- Policy gating for tool use, with approval-gated actions
- Golden-task evaluation harness and a developer CLI

The model path is currently a deterministic stub, so the platform shows the service boundaries and controls rather than live model quality.

### [Fine-Tuning + Retrieval Efficiency Lab](fine-tuning/01-finetuning-retrieval-efficiency/)

A support-QA project for studying retrieval cost against answer quality.

- LoRA-style query adapter on a frozen encoder
- Retrieval indexes at 768, 384, and 256 dimensions
- Scripts to compare recall, MRR, memory, latency, and reranked answer accuracy

Benchmark results are not published yet.

## Running the Tests

Install PyTorch, NumPy, and PyYAML along with the services' dependencies, then run each suite from its project directory:

```bash
cd sovereign-agent-platform && ./scripts/run_tests.sh
```

```bash
cd agent-sandbox && sudo ./setup.sh && sudo python3 -m pytest -q  # x86_64 Linux; see its README
```

```bash
cd fine-tuning/01-finetuning-retrieval-efficiency && python -m pytest tests -q
```

## Planned

These are ideas for future projects. None has been built in this repository.

| Project | Goal |
| --- | --- |
| End-to-end RAG | Hybrid search, reranking, and citations over a public corpus |
| Code review agent | Review diffs using linter, test, and repository tools |
| Customer support agents | Route queries to specialist agents with human handoff |
| Prompt optimization | Generate and evaluate prompt variants with significance testing |
| Guardrails | Input validation, output moderation, and rate limiting |
| Semantic code search | Natural-language search over functions and classes |
| Document extraction | Structured data from PDFs and scanned documents |
| LLM cost optimization | Caching, prompt compression, and model routing |
| Multimodal RAG | Joint retrieval over text and images |

## Related Work

- [AI Research Portfolio](https://github.com/DJ92/ai-research-portfolio)
- [ML System Design](https://github.com/DJ92/ml-system-design)
- [Technical notes](https://dj92.github.io/tech-notes)
