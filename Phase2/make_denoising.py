# convert_hotpotqa_to_new_jsonl.py
import json
import argparse

INSTRUCTION = (
    "Given a document and a query, reason step by step to identify only the parts of the document that are "
    "directly irrelevant to the query, and provide a concise summary of those irrelevant parts."
)

SEP = "\n\n\n"

def build_input(context: str, question: str) -> str:
    context = (context or "")
    question = (question or "").strip()

    docs = [d.strip() for d in context.split(SEP)]
    docs = [d for d in docs if d]  # 빈 문서 제거

    labeled_docs = [f"Document {i}: {doc}" for i, doc in enumerate(docs, start=1)]

    background = "\n".join(labeled_docs)
    return f"{INSTRUCTION}\nBackground:\n{background}\n\nQuestion: {question}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", required=True, help="Path to hotpotqa_parsed.jsonl")
    parser.add_argument("--out_path", required=True, help="Path to output jsonl")
    args = parser.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as fin, open(args.out_path, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)
            if "context" not in obj or "question" not in obj:
                raise RuntimeError(f"Line {i}: missing 'context' or 'question' keys")

            new_obj = {
                "input": build_input(obj["context"], obj["question"]),
                "output": ""
            }
            fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
