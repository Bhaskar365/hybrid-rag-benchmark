

import importlib

import pytest

MODULES = [
    "app", "config.settings",
    "core.vector_store_factory", "core.message_history_factory",
    "ingestion.ingest", "ingestion.chunk", "ingestion.vectorstore", "ingestion.embed",
    "retrieval.retriever", "retrieval.rag",
    # "evaluation.config", "evaluation.schemas", "evaluation.metrics",
    # "evaluation.splitter", "evaluation.chunk_loader",
    # "evaluation.question_generator", "evaluation.question_validator",
    # "evaluation.deduplicator", "evaluation.chunk_sampler",
    # "evaluation.llm_client", "evaluation.llm_client_async",
    # "evaluation.checkpoint_manager", "evaluation.dataset_builder",
    # "evaluation.retriever_adapter", "evaluation.run_evaluation",
    # "scripts.generate_dataset", "scripts.validate_dataset", "scripts.build_dataset",
    # "scripts.evaluate_retrievers", "scripts.evaluate_generation",
    # "scripts.evaluate_faithfulness",
]

@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    """Catches wrong-module imports, import-time side effects, and modules that have never been executed."""
    
    importlib.import_module(name)