"""GPT-2 chatbot inference and dialogue generation."""

import argparse
import gc
import re
import time

import pandas as pd
import torch

from src.config import (
    MODEL_NAME,
    FINAL_MODEL_DIR,
    RESULTS_DIR,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    REPETITION_PENALTY,
    DO_SAMPLE,
    SEED,
)

from src.preprocessing import (
    load_tokenizer,
    encode_prompt,
)

from src.model import load_model

from src.utils import set_seed


# ============================================================
# DEMONSTRATION QUESTIONS
# ============================================================

DEMO_QUESTIONS = [

    "Hello, how are you?",

    "What is your name?",

    "What are you doing?",

    "Where are you going?",

    "Can you help me?",

    "Are you happy?",

    "Why are you so sad?",

    "Do you like movies?",

    "What happened yesterday?",

    "Are you my friend?",

    "What do you think about love?",

    "What is the capital of Russia?",
]


# ============================================================
# RESPONSE GENERATION
# ============================================================

def generate_response(

    question,

    model,

    tokenizer,

    max_new_tokens=MAX_NEW_TOKENS,

    temperature=TEMPERATURE,

    top_k=TOP_K,

    top_p=TOP_P,

    repetition_penalty=REPETITION_PENALTY,

    do_sample=DO_SAMPLE,

    seed=None
):
    """Generate a response using the GPT-2 model."""

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if not 1 <= max_new_tokens < MAX_LENGTH:

        raise ValueError(
            "Invalid maximum number of generated tokens."
        )

    if seed is not None:

        set_seed(seed)

    model.eval()

    device = next(model.parameters()).device

    prompt_ids = encode_prompt(

        question,

        tokenizer,

        max_prompt_length=(

            MAX_LENGTH - max_new_tokens
        )
    )

    input_ids = torch.tensor(

        [prompt_ids],

        dtype=torch.long,

        device=device
    )

    attention_mask = torch.ones_like(
        input_ids
    )

    generation_arguments = {

        "input_ids": input_ids,

        "attention_mask": attention_mask,

        "max_new_tokens": max_new_tokens,

        "repetition_penalty": repetition_penalty,

        "do_sample": do_sample,

        "pad_token_id": tokenizer.pad_token_id,

        "eos_token_id": tokenizer.eos_token_id,

        "use_cache": True,
    }

    if do_sample:

        generation_arguments.update({

            "temperature": temperature,

            "top_k": top_k,

            "top_p": top_p,
        })

    if device.type == "cuda":

        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(

            **generation_arguments
        )

    if device.type == "cuda":

        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    prompt_length = input_ids.shape[1]

    # Exclude the original question from the response.

    generated_ids = outputs[

        0,

        prompt_length:
    ]

    assert (

        0 < generated_ids.numel() <= max_new_tokens
    )

    assert torch.equal(

        outputs[0, :prompt_length],

        input_ids[0]
    )

    raw_response = tokenizer.decode(

        generated_ids,

        skip_special_tokens=True

    ).strip()

    # Remove any additional dialogue role generated
    # after the first answer.

    response = re.split(

        r"\n\s*(?:Question|Answer):",

        raw_response,

        maxsplit=1,

        flags=re.IGNORECASE

    )[0].strip()

    generated_tokens = int(

        generated_ids.numel()
    )

    return {

        "question": question,

        "response": response,

        "raw_response": raw_response,

        "generated_tokens": generated_tokens,

        "generation_seconds": elapsed,

        "tokens_per_second": (

            generated_tokens / elapsed

            if elapsed > 0

            else 0.0
        ),

        "ended_with_eos": bool(

            generated_ids[-1].item()

            == tokenizer.eos_token_id
        ),
    }


# ============================================================
# GENERATION EXPERIMENT
# ============================================================

def generate_demo_responses(

    model_path,

    model_label,

    tokenizer,

    do_sample=True
):

    print("\n" + "=" * 65)

    print(f"LOADING: {model_label}")

    print("=" * 65)

    model = load_model(

        model_name_or_path=model_path,

        tokenizer=tokenizer
    )

    results = []

    for index, question in enumerate(

        DEMO_QUESTIONS
    ):

        result = generate_response(

            question,

            model,

            tokenizer,

            do_sample=do_sample,

            seed=SEED + index
        )

        result["model"] = model_label

        results.append(result)

        print(

            f"[{index + 1}/{len(DEMO_QUESTIONS)}] "

            f"Response generated."
        )

    del model

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return results


# ============================================================
# MODEL COMPARISON
# ============================================================

def compare_models(do_sample=True):

    tokenizer = load_tokenizer()

    print("=" * 65)

    print("GPT-2 RESPONSE GENERATION COMPARISON")

    print("=" * 65)

    print(f"Questions: {len(DEMO_QUESTIONS)}")

    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")

    print(

        f"Generation mode: "

        f"{'Sampling' if do_sample else 'Greedy'}"
    )

    if do_sample:

        print(f"Temperature: {TEMPERATURE}")

        print(f"Top-k: {TOP_K}")

        print(f"Top-p: {TOP_P}")

    print(

        f"Repetition penalty: "

        f"{REPETITION_PENALTY}"
    )

    baseline_results = generate_demo_responses(

        MODEL_NAME,

        "Pretrained GPT-2",

        tokenizer,

        do_sample=do_sample
    )

    finetuned_results = generate_demo_responses(

        FINAL_MODEL_DIR,

        "Fine-tuned GPT-2",

        tokenizer,

        do_sample=do_sample
    )

    comparison = []

    print("\n" + "=" * 65)

    print("RESPONSE COMPARISON")

    print("=" * 65)

    for index, (baseline, finetuned) in enumerate(

        zip(baseline_results, finetuned_results),

        start=1
    ):

        assert (

            baseline["question"]

            == finetuned["question"]
        )

        print(f"\nQUESTION {index}")

        print(f"User: {baseline['question']}")

        print(

            f"Pretrained: "

            f"{baseline['response'] or '[empty response]'}"
        )

        print(

            f"Fine-tuned: "

            f"{finetuned['response'] or '[empty response]'}"
        )

        print("-" * 65)

        comparison.append({

            "question": baseline["question"],

            "pretrained_response": (

                baseline["response"]
            ),

            "finetuned_response": (

                finetuned["response"]
            ),

            "pretrained_raw_response": (

                baseline["raw_response"]
            ),

            "finetuned_raw_response": (

                finetuned["raw_response"]
            ),

            "pretrained_tokens": (

                baseline["generated_tokens"]
            ),

            "finetuned_tokens": (

                finetuned["generated_tokens"]
            ),

            "pretrained_time": (

                baseline["generation_seconds"]
            ),

            "finetuned_time": (

                finetuned["generation_seconds"]
            ),

            "pretrained_ended_with_eos": (

                baseline["ended_with_eos"]
            ),

            "finetuned_ended_with_eos": (

                finetuned["ended_with_eos"]
            ),

            "generation_mode": (

                "sampling" if do_sample else "greedy"
            ),
        })

    dataframe = pd.DataFrame(comparison)

    filename = (

        "response_comparison.csv"

        if do_sample

        else "response_comparison_greedy.csv"
    )

    path = RESULTS_DIR / filename

    dataframe.to_csv(

        path,

        index=False,

        encoding="utf-8-sig"
    )

    assert len(dataframe) == len(DEMO_QUESTIONS)

    print("\n" + "=" * 65)

    print("GENERATION RESULTS")

    print("=" * 65)

    print(

        f"Pretrained average response length: "

        f"{dataframe['pretrained_tokens'].mean():.2f} tokens"
    )

    print(

        f"Fine-tuned average response length: "

        f"{dataframe['finetuned_tokens'].mean():.2f} tokens"
    )

    print(

        f"Pretrained average generation time: "

        f"{dataframe['pretrained_time'].mean():.4f}s"
    )

    print(

        f"Fine-tuned average generation time: "

        f"{dataframe['finetuned_time'].mean():.4f}s"
    )

    print(

        f"Pretrained EOS rate: "

        f"{dataframe['pretrained_ended_with_eos'].mean():.2%}"
    )

    print(

        f"Fine-tuned EOS rate: "

        f"{dataframe['finetuned_ended_with_eos'].mean():.2%}"
    )

    print(f"\nSaved: {path}")

    print("GENERATION LENGTH TEST: OK")

    print("PAIRED QUESTIONS TEST: OK")

    print("COMPARISON FILE TEST: OK")

    print("=" * 65)

    print("MODEL COMPARISON COMPLETED SUCCESSFULLY")

    print("=" * 65)

    return dataframe


# ============================================================
# INTERACTIVE CHATBOT
# ============================================================

def interactive_chat(

    pretrained=False,

    do_sample=True
):

    set_seed()

    tokenizer = load_tokenizer()

    model_path = (

        MODEL_NAME

        if pretrained

        else FINAL_MODEL_DIR
    )

    model = load_model(

        model_name_or_path=model_path,

        tokenizer=tokenizer
    )

    print("\n" + "=" * 65)

    print("INTERACTIVE GPT-2 CHATBOT")

    print("=" * 65)

    print(

        "Model: "

        + (

            "Pretrained GPT-2"

            if pretrained

            else "Fine-tuned GPT-2"
        )
    )

    print("Language: English")

    print("Mode: independent single-turn dialogue")

    print("Type 'exit' to finish the conversation.")

    print("=" * 65)

    while True:

        try:

            question = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):

            print("\nChat terminated.")

            break

        if question.lower() in {

            "exit",

            "quit",

            "выход",
        }:

            print("Chat terminated.")

            break

        if not question:

            continue

        try:

            result = generate_response(

                question,

                model,

                tokenizer,

                do_sample=do_sample
            )

            response = (

                result["response"]

                or "[empty response]"
            )

            print(f"Bot: {response}")

            print(

                f"[Tokens: {result['generated_tokens']} | "

                f"Time: {result['generation_seconds']:.2f}s]"
            )

        except KeyboardInterrupt:

            print("\nGeneration interrupted.")

            break

    del model

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="GPT-2 chatbot inference"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(

        "--compare",

        action="store_true",

        help="Compare pretrained and fine-tuned models"
    )

    group.add_argument(

        "--chat",

        action="store_true",

        help="Launch interactive chatbot"
    )

    parser.add_argument(

        "--pretrained",

        action="store_true",

        help="Use pretrained model in chat mode"
    )

    parser.add_argument(

        "--greedy",

        action="store_true",

        help="Disable random sampling"
    )

    arguments = parser.parse_args()

    do_sample = not arguments.greedy

    if arguments.chat:

        interactive_chat(

            pretrained=arguments.pretrained,

            do_sample=do_sample
        )

    else:

        compare_models(

            do_sample=do_sample
        )


if __name__ == "__main__":

    main()