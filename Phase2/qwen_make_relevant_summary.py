import argparse
import json
from pathlib import Path

from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-72B-Instruct"
DEFAULT_INPUT_JSONL = SCRIPT_DIR / "learning.jsonl"
DEFAULT_OUTPUT_JSONL = SCRIPT_DIR / "learning_Qwen2.5-72B-Instruct.jsonl"
DEFAULT_BATCH_SIZE = 16


def CoT_relevant_summary_prompt(document, query):
    return f"""
Below is a document.

Your task is to find and concisely summarize only
the parts of the document that are directly relevant to the
given query.

- Do not summarize the entire document.
- Exclude any information that is not related to the query.
- Focus only on the key points that are most relevant to the
query.

Query: {query}

Document:
{document}

Output format (MUST follow exactly):
[Relevant Summary]
(For this section, reason step-by-step in a Chain-of-
Thought (CoT) manner to identify the relevant information.
Show your thinking process as you determine which
parts of the document are relevant to the query. Then,
Summarize only the information directly related to the
query based on your reasoning. If nothing is relevant,
leave this section blank.)
"""


def load_qwen(model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    }

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return tokenizer, model


def get_terminator_ids(tokenizer):
    terminator_ids = []
    if tokenizer.eos_token_id is not None:
        terminator_ids.append(tokenizer.eos_token_id)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in terminator_ids:
        terminator_ids.append(im_end_id)

    return terminator_ids or None


def extract_relevant_summary(content):
    marker = "[Relevant Summary]"
    marker_idx = content.find(marker)
    if marker_idx == -1:
        return content.strip()
    return content[marker_idx:].strip()


def extract_document_and_query(sample):
    document = sample.get("document") or sample.get("context")
    query = sample.get("question") or sample.get("query")
    if document and query:
        return document, query

    source_input = sample.get("input", "")
    background_marker = "Background:"
    question_marker = "\n\nQuestion:"

    if background_marker not in source_input or question_marker not in source_input:
        return None, None

    _, background_and_question = source_input.split(background_marker, 1)
    document, query = background_and_question.rsplit(question_marker, 1)
    return document.strip(), query.strip()


def apply_qwen3_chat_template(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def CoT_run_batch(documents, queries, tokenizer, model, max_input_tokens, max_new_tokens):
    import torch

    prompt_texts = []
    for document, query in zip(documents, queries):
        prompt = CoT_relevant_summary_prompt(document, query)
        messages = [{"role": "user", "content": prompt}]
        prompt_texts.append(apply_qwen3_chat_template(tokenizer, messages))

    inputs = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )
    input_length = inputs["input_ids"].shape[-1]
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=get_terminator_ids(tokenizer),
        )

    response_ids = generated_ids[:, input_length:]
    contents = tokenizer.batch_decode(response_ids, skip_special_tokens=True)
    results = []

    for document, query, content in zip(documents, queries, contents):
        content = content.strip()
        relevant_summary = extract_relevant_summary(content)
        print(content)
        results.append(
            {
                "output": content,
                "query": query,
                "document": document,
                "relevant_summary": relevant_summary,
            }
        )

    return results


def append_result_to_jsonl(result, filename):
    with open(filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate relevant summaries with Qwen3-4B-Instruct-2507."
    )
    parser.add_argument("--input-jsonl", default=str(DEFAULT_INPUT_JSONL))
    parser.add_argument("--output-jsonl", default=str(DEFAULT_OUTPUT_JSONL))
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-input-tokens", type=int, default=7500)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output jsonl before writing.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        output_path.write_text("", encoding="utf-8")

    tokenizer, model = load_qwen(args.model_name)

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    end_idx = len(lines) - 1 if args.end_idx < 0 else min(args.end_idx, len(lines) - 1)
    start_idx = max(args.start_idx, 0)
    subset = lines[start_idx:end_idx + 1]
    batch = []

    def process_batch(records):
        documents = [record["document"] for record in records]
        queries = [record["question"] for record in records]
        results = CoT_run_batch(
            documents=documents,
            queries=queries,
            tokenizer=tokenizer,
            model=model,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )

        for record, result in zip(records, results):
            final_record = {
                "idx": record["idx"],
                "document": result["document"],
                "question": result["query"],
                "relevant_summary": result["relevant_summary"],
                "model_output": result["output"],
            }

            append_result_to_jsonl(final_record, output_path)

    for i, line in enumerate(
        tqdm(subset, desc=f"Processing {start_idx}~{end_idx}"),
        start=start_idx,
    ):
        sample = json.loads(line)

        document, query = extract_document_and_query(sample)

        if not document or not query:
            continue

        try:
            batch.append(
                {
                    "idx": i,
                    "document": document,
                    "question": query,
                }
            )
            if len(batch) < args.batch_size:
                continue

            process_batch(batch)
            batch = []

        except Exception as e:
            print(f"Error at idx={i}: {e}")
            batch = []
            continue

    if batch:
        try:
            process_batch(batch)
        except Exception as e:
            batch_indices = [record["idx"] for record in batch]
            print(f"Error at final batch idx={batch_indices}: {e}")


if __name__ == "__main__":
    main()
