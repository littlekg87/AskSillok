# Method

What the trainer does, the settings it uses, and the reasons behind the
settings that are not obvious. The numbers below are the ones in the shipped
configs; [configuration.md](configuration.md) explains each key, and
[reproducing.md](reproducing.md) gives the commands.

## The task as a training problem

Each entry of the *Veritable Records of the Chosŏn Dynasty* (the Sillok) is a
dated unit of metadata, an editorial title in modern Korean, and a body in
Classical Chinese. The title becomes the query and the body the document, which
turns the training split into 266,462 title–body pairs with no annotation step
([../data/README.md](../data/README.md) gives the derivation). The pairing is
asymmetric in two ways: the two sides are in different languages, and a title
is a phrase while a body can run to thousands of characters.

The model is a `Qwen3-Embedding` encoder with the base weights frozen and a
LoRA adapter trained on top, so that a Korean title and its Classical Chinese
body are placed near each other in one embedding space. At retrieval time the
model embeds a query once and ranks every document by cosine similarity.

## Settings

The first fourteen rows repeat Table 2 of the paper, which lists the
configuration in the terms the code uses; the rows after them are settings the
paper does not list.

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-Embedding-0.6B`, `-4B`, `-8B` (frozen) |
| Objective | InfoNCE contrastive, in-batch negatives |
| Similarity | cosine (last-token pooling, L2-normalized) |
| Temperature τ | 0.02 |
| Fine-tuning method | rsLoRA |
| Rank r / lora_alpha | 32 / 64 |
| Adapter modules | `q/k/v/o_proj` (attention) |
| Query prefix | none |
| Sequence length (query / body) | 64 / 1,024 tokens (2,048 at retrieval) |
| Learning rate | 6.0e-5 |
| Effective batch size | 256 |
| Training length | 1 epoch (1,041 steps) |
| Hardware | one NVIDIA H100 PCIe (80 GB) |
| Training time (0.6B / 4B / 8B) | 3.4 / 10.2 / 13.4 hours |
| Batch composition | micro-batch 16 x gradient accumulation 16 |
| In-batch negatives per query | 15 (one micro-batch) |
| Loss direction | query to document only |
| Optimizer | AdamW, weight decay 0, gradient clipping 1.0 |
| Schedule | cosine, 5% warmup (52 of 1,041 steps) |
| Precision | bfloat16, FlashAttention-2 (falls back to `sdpa`) |
| LoRA extras | DoRA off; dropout 0; no bias |
| Seed | 20260526 |

Pilot runs on the 0.6B model fixed these values, and the 4B and 8B runs use
the same values, so differences between the three models follow from model
size rather than from training. The three configs differ in two keys only:
gradient checkpointing is on for 4B and 8B and off for 0.6B, and the 0.6B
config samples its validation curve every 30 steps instead of every 100, which
costs little at that size. Neither key changes what the model learns; the
first changes memory use, the second changes how finely the curve is drawn.

## Objective

The loss is InfoNCE with in-batch negatives over one micro-batch of `B = 16`
pairs. With unit vectors `q_i` and `d_j`, the score is the cosine
`s_ij = q_i . d_j` and

```
L = -(1/B) * sum_i log( exp(s_ii / tau) / sum_j exp(s_ij / tau) )
```

Row `i` is the only positive for query `i`; the other fifteen documents in the
micro-batch are its negatives. The trainer computes the loss in one direction
only, query to document, which is the direction retrieval runs in; it does not
add the symmetric document-to-query term (`sillok_ft/modeling.py`, `infonce`).

The temperature of 0.02 is small by design. Cosine scores fall in `[-1, 1]`, so
dividing by 0.02 spreads the logits over `[-50, 50]`, and the softmax then
concentrates its mass on the few documents closest to the query. The hardest
negatives in the batch dominate the gradient instead of all fifteen
contributing equally.

## Negatives: the micro-batch is the pool

The trainer computes the loss inside each accumulation micro-batch, so a query
is scored against the 16 documents in its own micro-batch and never against
the other 240 in the effective batch. Gradient accumulation divides each
micro-batch loss by 16, sums the gradients, and steps once per 256 pairs; it
steadies the update, but it does not widen the contrastive denominator.
Raising `grad_accum` therefore smooths the gradient without adding negatives;
only `micro_batch` adds negatives.

Both numbers are the same across the three sizes so that the models are
trained under the same objective. For the same reason the 4B and 8B configs
turn on gradient checkpointing rather than shrinking the micro-batch: the
memory cost is paid in recomputation so that the negative pool stays at
fifteen.

The negatives are random: the other fifteen pairs that the shuffle placed in
the micro-batch. The trainer mines no hard negatives and caches no negatives
across batches, so the training signal depends on the data and the batch
alone, and the recipe is the same for all three sizes. Two properties of the
data make random negatives safe. The dataset build removes exact-duplicate
bodies ([../data/README.md](../data/README.md)), so a negative can never be an
unmarked copy of the target document; and with 333,077 distinct entries,
fifteen random draws rarely land on an entry about the same event, which is
the case where a random negative would be a false one.

## Encoding contract

The trainer, the evaluation, and inference produce embeddings the same way:

```
text -> tokenizer (no instruction prefix) -> encoder -> last-token pooling -> L2 normalize -> cast to fp32
```

*Last-token pooling.* `Qwen3-Embedding` is built on a causal decoder, so the
last non-padding position is the only one whose representation has attended
to the whole input. The tokenizer appends an end-of-text token to every input,
and that token's position is the one pooled; it is the base model's own
pooling. Mean pooling over a causal encoder averages positions that have seen
different prefixes. The tokenizer pads on the right, which the
`attention_mask.sum(-1) - 1` index in `last_token_pool` assumes.

*No instruction prefix.* The base model's general-purpose recipe puts an
instruction in front of each query. The Sillok task has one query type, so a
fixed prefix would add tokens without adding information, and leaving it out
keeps the contract identical across training, evaluation, and serving.

*Cast to fp32.* The pooled vector is L2-normalized in the model's dtype,
bfloat16, and the unit vector is then cast to fp32, so that every similarity,
and every logit a similarity becomes after division by 0.02, is computed in
fp32. Measured on the 0.6B model, a similarity matrix computed in bfloat16 is
off by up to `8e-3`, which is 0.4 logits at this temperature; the bfloat16
unit norm itself is within `2e-3` of one. The cast is part of the contract:
the released adapters were trained and scored in this order, and normalizing
in fp32 first moves similarities by a few thousandths.

Loading the adapters through a stack that adds a prefix or applies mean
pooling produces wrong vectors without raising an error. For that reason a
merged model written by the merge step carries no sentence-transformers
pooling configuration; see [models.md](models.md).

Padding is dynamic: each micro-batch is padded to its own longest member, so
`query_seq` and `doc_seq` are caps, not fixed lengths.

## LoRA

The adapter sits on the four attention projections of every layer, rank 32,
alpha 64, with rank-stabilized scaling; the feed-forward projections stay
frozen. Classic LoRA scales the adapter's contribution by `alpha / r`, which
is 2 here; rsLoRA scales by `alpha / sqrt(r)`, about 11.3. The rank-stabilized
form keeps the size of the update roughly independent of the rank, so the
learning rate does not have to be retuned when the rank changes. DoRA is off,
dropout is zero, and no bias terms are trained.

The adapter holds about 1.5% of the 0.6B model's parameter count, and the
encoder's own weights stay frozen. A run saves the adapter, and the merge step
later folds it into the base weights.

## Optimization and schedule

AdamW at `6.0e-5` with no weight decay; the trainer clips the gradients of the
trainable parameters to a global norm of 1.0 before each step. The learning
rate warms up linearly over the first 5% of steps and then follows a cosine
decay to zero at the last step.

The step count follows from the data: `steps_per_epoch = ceil(266,462 / 256)
= 1,041`, and `epochs: 1.0` gives 1,041 optimizer steps. A fractional
`epochs` is allowed and rounds to the nearest step; `train_steps > 0`
replaces the epoch arithmetic outright. When an epoch boundary falls inside a
run, the pair iterator reshuffles and continues, so a batch is never short.

## Sequence lengths

Titles are short, and 64 query tokens is above their 99th percentile. The
trainer truncates bodies at 1,024 tokens during training, which holds the
complete body for 96.9% of the pairs, and the evaluation truncates at 2,048.
Training at 1,024 bounds activation memory on the document side, which is
where nearly all of it goes; evaluating at 2,048 matches the length used in
serving, so the reported numbers measure the model as deployed rather than as
trained.

## Evaluation

Three evaluations appear in the repository and the paper, and they answer
different questions.

During training, the trainer scores a slice of `dev_eval_n = 500` validation
pairs every `eval_every` steps: it ranks the 500 titles against the 500
bodies at the training document length. That pool is small by construction
and its numbers are optimistic; it exists to show the shape of the curve, and
in particular where the curve flattens, not to report quality.

At the end of a run, and on demand afterwards, the trainer scores the adapter
on a fixed pool of 20,000 documents and 3,000 queries at the retrieval
document length. The pool is the same for every run and every model size,
which makes runs comparable with each other.

The paper's test-set scores use a larger pool: every title in the held-out
test split is a query, and the model ranks it against all 33,307 test bodies.
The evaluation command scores any directory that holds a `corpus.jsonl` and a
`queries.jsonl`, so the test split can be scored the same way;
[reproducing.md](reproducing.md) gives the steps.

In every case the model ranks each query against the whole pool. The target is
the body paired with the query (the `gold_id` field in the query file); its
rank is the number of documents scoring strictly higher than the target plus
one, so ties favor the target. The evaluation stores the per-query target
rank, and the reported measures follow from it: Recall@k (R@k) is the share
of queries whose target appears within the first k results, MRR@10 averages
the reciprocal rank of targets found within the top ten and assigns zero to
the rest, and the median target rank is the middle value of the ranks across
all queries. R@k and MRR@k for any k can be recomputed later from the stored
ranks without re-encoding anything.

## Precision and memory

Weights and activations are bfloat16 with FlashAttention-2; the trainer uses
`sdpa` when FlashAttention-2 cannot be initialized and records the backend it
used in the run. The trainer is a single process on a single GPU; it has no
distributed mode, and the released runs did not need one. All three models
fit on one 80 GB card: the 0.6B model without gradient checkpointing, the 4B
and 8B models with it. The released runs took 3.4, 10.2, and 13.4 hours on one
H100 PCIe.
