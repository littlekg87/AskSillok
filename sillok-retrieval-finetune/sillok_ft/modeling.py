"""Model construction, text encoding, and the contrastive objective.

Encoding contract (identical at training, evaluation, and inference time):
    no instruction prefix -> last-token pooling -> L2 normalization
    -> cast to fp32.
Similarity is the dot product of those unit vectors, i.e. cosine similarity,
computed in fp32.
Departing from this at inference time silently degrades retrieval quality.
"""
from __future__ import annotations


def build_model(cfg: dict):
    """Load the base encoder and wrap it in a LoRA adapter.

    Returns `(tokenizer, model, param_stats, attn_impl_used)`. The requested
    attention implementation falls back to `sdpa` when it cannot be initialized,
    except for authentication failures, which are re-raised with a clear cause.
    """
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    model_name = cfg["model_name"]
    dtype = getattr(torch, cfg["dtype"])
    attn = cfg["attn_impl"]

    print(f"[model] tokenizer {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _load(attn_impl):
        if attn_impl == "flash_attention_2":
            # transformers only checks that the package is installed, so a wheel
            # built against a different torch ABI still loads here and fails at
            # the first forward pass, past the fallback below. Import it now, so
            # that a broken install is caught where it can be handled.
            import flash_attn  # noqa: F401
        return AutoModel.from_pretrained(
            model_name, torch_dtype=dtype, attn_implementation=attn_impl)

    print(f"[model] {model_name} dtype={cfg['dtype']} attn={attn}")
    attn_used = attn
    try:
        model = _load(attn)
    except Exception as exc:
        # A gated or unauthenticated repository fails the same way under any
        # attention backend, so retrying with sdpa would only hide the cause.
        message = str(exc).lower()
        if any(token in message for token in (
                "gated", "401", "unauthorized", "authenticate", "access to model",
                "repository not found", "use_auth_token", "huggingface_hub")):
            raise RuntimeError(
                f"could not load {model_name}: this looks like a Hugging Face "
                f"authentication or license-acceptance problem, not an attention "
                f"backend problem. Set HF_TOKEN and accept the model license. "
                f"Original error: {exc}") from exc
        print(f"[model] {attn} unavailable ({exc}); falling back to sdpa")
        attn_used = "sdpa"
        model = _load("sdpa")

    if cfg["grad_checkpoint"]:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=list(cfg["lora_target"]),
        use_rslora=cfg["use_rslora"],
        use_dora=cfg["use_dora"],
        task_type=TaskType.FEATURE_EXTRACTION,
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if torch.cuda.is_available():
        model.cuda()
    stats = {"params_total": int(total), "params_trainable": int(trainable),
             "trainable_ratio": (trainable / total) if total else 0.0}
    return tokenizer, model, stats, attn_used


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def last_token_pool(hidden, attention_mask):
    """Take the hidden state of each sequence's last non-padding token."""
    import torch
    last_index = attention_mask.sum(-1) - 1
    return hidden[torch.arange(hidden.size(0), device=hidden.device), last_index]


def encode(tokenizer, model, texts, max_seq, dev=None):
    """Encode texts into unit-norm embeddings. Returns `(embeddings, input_shape)`."""
    import torch.nn.functional as F
    dev = dev or device()
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_seq,
                      return_tensors="pt").to(dev)
    out = model(**batch, output_hidden_states=False, use_cache=False)
    pooled = last_token_pool(out.last_hidden_state, batch["attention_mask"])
    # Normalize in the model dtype, then cast, so that the similarities and
    # the logits they become after dividing by tau are computed in fp32. A
    # bf16 similarity matrix is off by up to ~8e-3, which is 0.4 logits at
    # tau 0.02; the bf16 unit norm itself is within ~2e-3 of one.
    return F.normalize(pooled, dim=-1).float(), batch["input_ids"].shape


def infonce(query_emb, doc_emb, tau: float):
    """In-batch InfoNCE: row i of the batch is the only positive for query i."""
    import torch
    import torch.nn.functional as F
    logits = (query_emb @ doc_emb.T) / tau
    labels = torch.arange(query_emb.size(0), device=query_emb.device)
    return F.cross_entropy(logits, labels)


def batched_encode(tokenizer, model, texts, max_seq, batch_size, keep_on_device=False):
    """Encode a long list of texts in fixed-size chunks under `no_grad`."""
    import torch
    chunks = []
    for start in range(0, len(texts), batch_size):
        with torch.no_grad():
            emb, _ = encode(tokenizer, model, texts[start:start + batch_size], max_seq)
        chunks.append(emb if keep_on_device else emb.cpu())
    return torch.cat(chunks, dim=0)
