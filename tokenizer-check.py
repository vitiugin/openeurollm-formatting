from transformers import AutoTokenizer, PreTrainedTokenizerFast

TOKENIZERS = [
    "openeurollm/tokenizer-256k",
    "openeurollm/tokenizer-256k-v2",
    "openai/gpt-oss-120b",
]

SAMPLES = {
    "web": (
        "Language models are trained on large collections "
        "of documents from diverse sources."
    ),

    "multilingual": (
        "Suomen kieli on kiinnostava.\n"
        "Математическое рассуждение.\n"
        "La inteligencia artificial.\n"
        "数学推理与语言模型。"
    ),

    "instruction_plain": (
        "What is the capital of Finland?\n\n"
        "The capital of Finland is Helsinki."
    ),

    "instruction_roles": (
        "User:\n"
        "What is the capital of Finland?\n\n"
        "Assistant:\n"
        "The capital of Finland is Helsinki."
    ),

    "instruction_markdown": (
        "### Question\n"
        "What is the capital of Finland?\n\n"
        "### Answer\n"
        "The capital of Finland is Helsinki."
    ),

    "instruction_chatml": (
        "<|im_start|>user\n"
        "What is the capital of Finland?<|im_end|>\n"
        "<|im_start|>assistant\n"
        "The capital of Finland is Helsinki.<|im_end|>"
    ),

    "instruction_gemma": (
        "<start_of_turn>user\n"
        "What is the capital of Finland?<end_of_turn>\n"
        "<start_of_turn>model\n"
        "The capital of Finland is Helsinki.<end_of_turn>"
    ),

    "reasoning": (
        "Calculate the sum of integers from 1 to 100.\n\n"
        "<think>\n"
        "We can use the arithmetic series formula.\n"
        "S = n(n+1)/2 = 100*101/2 = 5050.\n"
        "</think>\n"
        "The answer is 5050."
    ),

    "math_latex": (
        r"\frac{d}{dx}x^2 = 2x"
        "\n"
        r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}"
    ),

    "code": (
        "def factorial(n: int) -> int:\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    return n * factorial(n - 1)\n"
    ),

    "agentic": (
        "User:\nCalculate the average of a list.\n\n"
        "Assistant:\nI will use the calculator tool.\n"
        "<tool_call>\n"
        '{"name": "mean", "arguments": {"values": [2, 4, 6]}}\n'
        "</tool_call>\n"
        "Tool:\n"
        "<tool_response>\n"
        '{"result": 4.0}\n'
        "</tool_response>\n"
        "Assistant:\nThe average is 4."
    ),

    "terminal_output": (
        "$ python test.py\n"
        "Running tests...\n"
        "    test_sum ........ PASSED\n"
        "    test_mean ....... PASSED\n"
        "\n"
        "2 passed in 0.03s\n"
    ),

    "whitespace": (
        "a b\n"
        "    four spaces\n"
        "        eight spaces\n"
        "\tone tab\n\n\n"
        "multiple newlines\n"
    ),
}

MARKERS = [
    "<|im_start|>",
    "<|im_end|>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<think>",
    "</think>",
    "<tools>",
    "</tools>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|message|>",
    "<|return|>",
]

results = {}

for name in TOKENIZERS:
    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            name,
            use_fast=True,
        )
    except Exception as e:
        print(f"AutoTokenizer failed: {e}")
        print("Trying PreTrainedTokenizerFast...")

        tokenizer = PreTrainedTokenizerFast.from_pretrained(name)

    results[name] = {}

    print("Vocabulary size:", tokenizer.vocab_size)
    print("Effective vocabulary size:", len(tokenizer))
    print("BOS ID:", tokenizer.bos_token_id)
    print("EOS ID:", tokenizer.eos_token_id)
    print("PAD ID:", tokenizer.pad_token_id)

    print("\nTEXT TOKENIZATION")
    print("-" * 90)

    for sample_name, text in SAMPLES.items():
        ids = tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        decoded = tokenizer.decode(
            ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        roundtrip_ok = text == decoded

        unk_count = (
            ids.count(tokenizer.unk_token_id)
            if tokenizer.unk_token_id is not None
            else 0
        )

        results[name][sample_name] = len(ids)

        print(
            f"{sample_name:25s} "
            f"tokens={len(ids):5d} "
            f"bytes/token={len(text.encode('utf-8')) / max(len(ids), 1):6.2f} "
            f"unk={unk_count:3d} "
            f"roundtrip={'OK' if roundtrip_ok else 'FAIL'}"
        )

        if not roundtrip_ok:
            print("  Original:", repr(text))
            print("  Decoded: ", repr(decoded))

    print("\nSPECIAL TOKEN CHECK")
    print("-" * 90)

    for marker in MARKERS:
        ids = tokenizer.encode(
            marker,
            add_special_tokens=False,
        )

        atomic = len(ids) == 1
        registered = marker in tokenizer.get_vocab()
        special = atomic and ids[0] in tokenizer.all_special_ids

        print(
            f"{marker:22s} "
            f"registered={str(registered):5s} "
            f"atomic={str(atomic):5s} "
            f"special={str(special):5s} "
            f"ids={ids}"
        )

    print("\nNATIVE CHAT TEMPLATE")
    print("-" * 90)

    messages = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "The answer is 4."},
    ]

    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        print(repr(rendered))

    except Exception as e:
        print("Chat template unavailable or failed:", str(e))


# Comparative summary
print("\n" + "=" * 90)
print("TOKEN COUNT COMPARISON")
print("=" * 90)

short_names = ["OELLM-v1", "OELLM-v2", "GPT-OSS"]

print(
    f"{'Sample':25s}"
    + "".join(f"{name:>16s}" for name in short_names)
)

for sample_name in SAMPLES:
    print(
        f"{sample_name:25s}"
        + "".join(
            f"{results[name][sample_name]:16d}"
            for name in TOKENIZERS
        )
    )