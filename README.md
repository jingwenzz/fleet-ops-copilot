# FleetOps Copilot

Device operations assistant that answers questions over operations documents with citations, refuses when evidence is insufficient, and uses tools over simulated fleet data for diagnosis.

Status: early build. Corpus ingestion and chunking are in place. Retrieval, the question answering service, the agent loop, and evaluation are built in later steps and are not claimed here.

All fleet and document content in `corpus/` is fictional simulation data for a portfolio project.

## Layout

- `corpus/`: self authored Markdown operations documents with front matter metadata.
- `src/fleet_ops_copilot/`: chunking, provider interfaces, local vector store, and ingestion.
- `tests/`: offline tests using a deterministic fake embedding provider. No API key is required.
- `DESIGN.md`: architecture, corpus plan, and evaluation plan.

## Run tests

```bash
python -m pytest
```

## Limitations

Small self authored corpus, simulated data only, fake embedding provider for offline tests, and no production deployment claims.
