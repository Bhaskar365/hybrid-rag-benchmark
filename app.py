

import sys

from retrieval.rag import ask

SESSION_ID = "cli-session"

def query(question):

    answer_text = ""
    citations= []
    sources_out = []

    for event in ask(question, session_id=SESSION_ID):

        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

        if event["type"] == "answer":
            answer_text += event["answer"]
            print(event["content"], end="", flush=True)

        elif event["type"] == "sources":
            print("\n\nSources:")

            for source in event["content"]:
                citations.append(source["citation_id"])
                sources_out.append(source)
                print(
                    f"[{source['citation_id']}] "
                    f"{source['filename']} "
                    f"(page {source['page']})"
                )

    print()

    return {
        "question": question,
        "answer": answer_text,
        "retrieved_chunks": citations,
        "sources": sources_out
    }


def main():

    print("Ask a question (blank line or 'exit' to quit).")

    while True:
        question = input("\n>>> ").strip()
        if question.lower() in {"", "exit", "quit"}:
            break
        query(question)


if __name__ == "__main__":
    main()
