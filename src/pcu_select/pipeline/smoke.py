"""Network-free, real-model integration fixture. Random weights test execution, not quality."""
from __future__ import annotations

import json
from pathlib import Path


def make_smoke_request(root: Path) -> dict:
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (BertConfig, BertModel, LlamaConfig, LlamaForCausalLM,
                              PreTrainedTokenizerFast)
    from sentence_transformers import SentenceTransformer
    import sentence_transformers.models as models

    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    words = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "What", "is", "plus", "?", "####"]
    words += [str(i) for i in range(100)]
    tokenizer = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]",
                                  unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    llama_dir, bert_dir, semantic_dir = root / "llama", root / "bert", root / "semantic"
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=32,
        intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=128, pad_token_id=0, bos_token_id=2, eos_token_id=3))
    llama.save_pretrained(llama_dir)
    tok.save_pretrained(llama_dir)
    bert = BertModel(BertConfig(vocab_size=len(words), hidden_size=24, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=128, pad_token_id=0))
    bert.save_pretrained(bert_dir)
    tok.save_pretrained(bert_dir)
    sem = SentenceTransformer(modules=[models.Transformer(str(bert_dir), max_seq_length=64),
                                       models.Pooling(24)], device="cpu")
    sem.save_pretrained(str(semantic_dir))

    def write(name, rows):
        path = root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    pool = write("pool.jsonl", [{"instruction": f"What is {i} plus 1 ?", "output": f"#### {i + 1}"}
                                 for i in range(16)])
    train = write("gsm8k_train.jsonl", [{"question": f"What is {i} plus 2 ?", "answer": f"#### {i + 2}"}
                                       for i in range(4)])
    evaluation = write("gsm8k_eval.jsonl", [{"question": f"What is {i} plus 3 ?", "answer": f"#### {i + 3}"}
                                          for i in range(2)])
    config = {"model": str(llama_dir), "pool": {"path": pool, "format": "pool"},
        "tasks": [{"name": "gsm8k", "train": train, "eval": evaluation, "sketch_size": 2}],
        "pefts": ["L-r8-qv", "IA3-attnmlp"], "budgets": [0.25], "seeds": [0],
        "offline": {"semantic_model": str(semantic_dir), "device": "cpu", "model_dtype": "float32",
            "feature_batch_size": 4, "d_proj": 8, "max_len": 64, "q_hi_total": 20,
            "q_hi_eval": 4, "anchor_warm_steps": 2, "anchor_warm_slice": 4,
            "scorer_epochs_phase_a": 20, "scorer_epochs_phase_b": 20, "scorer_batch_size": 16,
            "scorer_val_peft_count": 0, "scorer_val_task_count": 0},
        "target": {"max_steps": 2, "batch_size": 2, "dtype": "float32"},
        "evaluation": {"max_new_tokens": 4, "max_len": 64}}
    (root / "request.json").write_text(json.dumps(config, indent=2))
    return config
