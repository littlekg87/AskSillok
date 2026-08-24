"""Fine-tuning of Qwen3-Embedding retrieval models on Sillok title-body pairs.

Modules:
    build_dataset Rebuild the released train/dev/test files from the source XML.
    config        YAML config loading, validation, and run identity (cfg hash).
    data          JSONL pair loading and the shuffled epoch iterator.
    modeling      Base model + LoRA construction, encoding, InfoNCE loss.
    evaluation    Dev-trajectory and fixed-pool retrieval evaluation, and a
                  command line for scoring an already-trained model.
    checkpointing Adapter snapshots, resumable checkpoints, adapter manifest.
    provenance    Environment/git/dataset fingerprints written next to each run.
    plots         Training curves (loss, lr, grad norm, step time, dev metrics).
    train         The training entry point (`python -m sillok_ft.train`).
    merge         LoRA adapter to base-weight merge (`python -m sillok_ft.merge`).
"""

__version__ = "1.0.0"
