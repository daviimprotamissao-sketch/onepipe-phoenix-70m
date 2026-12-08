from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from scripts.finetune import encode_record


def tiny_tokenizer():
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(
        ["System: Be clear. User: What is 2 + 2? Assistant: 4."] * 3,
        trainer,
    )
    return tokenizer


def test_sft_masks_prompt_and_trains_assistant_tokens():
    tokenizer = tiny_tokenizer()
    ids, labels = encode_record(
        tokenizer,
        {"messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4."},
        ]},
        max_length=64,
    )
    assert ids.shape == labels.shape == (64,)
    assert (labels == -100).any()
    assert (labels != -100).any()
    assert (labels[1:] != -100).any()


def test_sft_accepts_prompt_completion_format():
    tokenizer = tiny_tokenizer()
    ids, labels = encode_record(
        tokenizer, {"prompt": "Explain gravity.", "completion": "Mass attracts mass."},
        max_length=64,
    )
    assert ids.shape == labels.shape == (64,)
    assert (labels != -100).any()
