"""Programmatically analyze BERT attention heads across multiple sentences."""
import sys
import numpy as np
import tensorflow as tf
from transformers import AutoTokenizer, TFBertForMaskedLM

MODEL = "bert-base-uncased"
K = 3


def get_mask_token_index(mask_token_id, inputs):
    input_ids = inputs.input_ids[0].numpy()
    for i, token_id in enumerate(input_ids):
        if token_id == mask_token_id:
            return i
    return None


def analyze_sentence(text, tokenizer, model):
    """Run BERT on a sentence and return tokens + attention weights."""
    inputs = tokenizer(text, return_tensors="tf")
    mask_idx = get_mask_token_index(tokenizer.mask_token_id, inputs)
    if mask_idx is None:
        return None, None, None, None

    result = model(**inputs, output_attentions=True)
    tokens = inputs.tokens()

    # Get predictions
    mask_token_logits = result.logits[0, mask_idx]
    top_tokens = tf.math.top_k(mask_token_logits, K).indices.numpy()
    predictions = [tokenizer.decode([t]) for t in top_tokens]

    return tokens, result.attentions, mask_idx, predictions


def find_patterns(sentences_data):
    """
    Analyze attention patterns across sentences.
    For each (layer, head), compute what each token attends to most.
    """
    # BERT base: 12 layers, 12 heads
    n_layers = 12
    n_heads = 12

    # Collect per-head patterns
    # For each head, store the most attended-to token offset for each position
    head_patterns = {}
    for layer in range(n_layers):
        for head in range(n_heads):
            head_patterns[(layer, head)] = []

    for tokens, attentions, mask_idx, preds in sentences_data:
        if tokens is None:
            continue
        n_tokens = len(tokens)

        for layer_idx, layer in enumerate(attentions):
            for head_idx in range(layer.shape[1]):
                weights = layer[0][head_idx].numpy()

                for i in range(n_tokens):
                    # Find which token position gets max attention from token i
                    max_j = int(np.argmax(weights[i]))
                    head_patterns[(layer_idx, head_idx)].append({
                        'from_idx': i,
                        'to_idx': max_j,
                        'from_token': tokens[i],
                        'to_token': tokens[max_j],
                        'weight': float(weights[i][max_j])
                    })

    return head_patterns


def score_heads(head_patterns):
    """Score each head for interesting patterns."""
    scores = {}

    for (layer, head), patterns in head_patterns.items():
        prev_token_count = 0  # token i attends to i-1
        next_token_count = 0  # token i attends to i+1
        self_attn_count = 0   # token i attends to itself
        cls_attn_count = 0    # token attends to [CLS]
        sep_attn_count = 0    # token attends to [SEP]
        total = len(patterns)

        for p in patterns:
            offset = p['to_idx'] - p['from_idx']
            if offset == -1:
                prev_token_count += 1
            elif offset == 1:
                next_token_count += 1
            elif offset == 0:
                self_attn_count += 1
            if p['to_token'] == '[CLS]':
                cls_attn_count += 1
            if p['to_token'] == '[SEP]':
                sep_attn_count += 1

        prev_pct = prev_token_count / total if total > 0 else 0
        next_pct = next_token_count / total if total > 0 else 0
        self_pct = self_attn_count / total if total > 0 else 0
        cls_pct = cls_attn_count / total if total > 0 else 0
        sep_pct = sep_attn_count / total if total > 0 else 0

        scores[(layer, head)] = {
            'prev': prev_pct,
            'next': next_pct,
            'self': self_pct,
            'cls': cls_pct,
            'sep': sep_pct,
            'total_patterns': total
        }

    return scores


def detailed_head_analysis(tokens, attentions, layer, head):
    """Print detailed analysis of what a specific head does."""
    weights = attentions[layer][0][head].numpy()
    n = len(tokens)

    print(f"\n=== Layer {layer+1}, Head {head+1} ===")
    print(f"Tokens: {tokens}")

    # For each token, show where it attends most
    for i in range(n):
        # Get top 3 attention targets for this token
        top3_idx = np.argsort(weights[i])[-3:][::-1]
        top_vals = weights[i][top3_idx]
        desc = ", ".join(
            f"{tokens[j]} ({v:.3f})" for j, v in zip(top3_idx, top_vals)
        )
        print(f"  {tokens[i]:12s} -> {desc}")

    # Print the matrix summary
    print("\n  Attention matrix (row=from, col=to):")
    header = "         " + "".join(f"{t[:8]:>9s}" for t in tokens)
    print(header)
    for i in range(n):
        row = "".join(f"{weights[i][j]:9.3f}" for j in range(n))
        print(f"  {tokens[i]:7s} {row}")


def main():
    print("Loading BERT model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = TFBertForMaskedLM.from_pretrained(MODEL, from_pt=True, use_safetensors=False)
    print("Model loaded.\n")

    # Test sentences covering different linguistic relationships
    test_sentences = [
        # Direct object (verb -> object)
        "The cat chased the [MASK].",
        "She read the [MASK] carefully.",
        # Adjective -> noun
        "It was a [MASK] day for a picnic.",
        "The [MASK] building stood tall.",
        # Preposition relationships
        "The book is [MASK] the table.",
        "She walked [MASK] the park.",
        # Pronouns and references
        "John said [MASK] was tired.",
        "The teacher gave [MASK] a homework assignment.",
        # Determiner -> noun
        "I saw [MASK] dog in the yard.",
        "She bought [MASK] apple from the store.",
    ]

    results = []
    for sent in test_sentences:
        tokens, attentions, mask_idx, preds = analyze_sentence(sent, tokenizer, model)
        if tokens is None:
            print(f"No mask in: {sent}")
            continue
        print(f"Sentence: {sent}")
        print(f"  Predictions: {preds}")
        print(f"  Tokens: {tokens}")
        print(f"  Mask index: {mask_idx}")
        results.append((tokens, attentions, mask_idx, preds))
        print()

    # Find patterns
    print("=" * 70)
    print("ANALYZING ATTENTION PATTERNS ACROSS ALL SENTENCES")
    print("=" * 70)

    patterns = find_patterns(results)
    scores = score_heads(patterns)

    # Find heads with interesting patterns
    print("\n--- Heads with strong 'previous token' attention ---")
    prev_heads = sorted(scores.items(), key=lambda x: x[1]['prev'], reverse=True)
    for (layer, head), s in prev_heads[:5]:
        if s['prev'] > 0.3:
            print(f"  Layer {layer+1}, Head {head+1}: {s['prev']:.1%} prev-token")

    print("\n--- Heads with strong 'next token' attention ---")
    next_heads = sorted(scores.items(), key=lambda x: x[1]['next'], reverse=True)
    for (layer, head), s in next_heads[:5]:
        if s['next'] > 0.3:
            print(f"  Layer {layer+1}, Head {head+1}: {s['next']:.1%} next-token")

    print("\n--- Heads with strong self-attention ---")
    self_heads = sorted(scores.items(), key=lambda x: x[1]['self'], reverse=True)
    for (layer, head), s in self_heads[:5]:
        if s['self'] > 0.3:
            print(f"  Layer {layer+1}, Head {head+1}: {s['self']:.1%} self-attn")

    print("\n--- Heads with strong [CLS] attention ---")
    cls_heads = sorted(scores.items(), key=lambda x: x[1]['cls'], reverse=True)
    for (layer, head), s in cls_heads[:5]:
        if s['cls'] > 0.2:
            print(f"  Layer {layer+1}, Head {head+1}: {s['cls']:.1%} [CLS]")

    print("\n--- Heads with strong [SEP] attention ---")
    sep_heads = sorted(scores.items(), key=lambda x: x[1]['sep'], reverse=True)
    for (layer, head), s in sep_heads[:5]:
        if s['sep'] > 0.2:
            print(f"  Layer {layer+1}, Head {head+1}: {s['sep']:.1%} [SEP]")

    # Show detailed analysis for top interesting heads
    # Use the last sentence's tokens/attentions for the detailed view
    last_tokens, last_attentions, _, _ = results[-1]

    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS OF INTERESTING HEADS")
    print("(using last sentence)")

    # Previous-token head
    for (layer, head), s in prev_heads[:1]:
        detailed_head_analysis(last_tokens, last_attentions, layer, head)

    # Next-token head
    for (layer, head), s in next_heads[:1]:
        detailed_head_analysis(last_tokens, last_attentions, layer, head)

    # [CLS]-attending head
    for (layer, head), s in cls_heads[:1]:
        detailed_head_analysis(last_tokens, last_attentions, layer, head)

    # SEP-attending head
    for (layer, head), s in sep_heads[:1]:
        detailed_head_analysis(last_tokens, last_attentions, layer, head)

    # Self-attention head
    for (layer, head), s in self_heads[:1]:
        detailed_head_analysis(last_tokens, last_attentions, layer, head)

    # Now do specific linguistic analysis
    print("\n" + "=" * 70)
    print("MASK TOKEN ATTENTION ANALYSIS")
    print("(Which heads does [MASK] use to attend to relevant words?)")
    print("=" * 70)

    # For each sentence, see where [MASK] attends in each head
    for tokens, attentions, mask_idx, preds in results:
        if mask_idx is None:
            continue
        print(f"\nSentence: {' '.join(t.replace('##', '') for t in tokens)}")
        print(f"Predictions: {preds}")

        # Find heads where [MASK] has clear attention focus
        for layer_idx in range(len(attentions)):
            for head_idx in range(attentions[layer_idx].shape[1]):
                weights = attentions[layer_idx][0][head_idx].numpy()
                mask_weights = weights[mask_idx]
                top_idx = int(np.argmax(mask_weights))
                top_val = float(mask_weights[top_idx])
                if top_val > 0.3 and top_idx != mask_idx:
                    print(f"  L{layer_idx+1} H{head_idx+1}: [MASK]->'{tokens[top_idx]}' "
                          f"({top_val:.3f})")


if __name__ == "__main__":
    main()
