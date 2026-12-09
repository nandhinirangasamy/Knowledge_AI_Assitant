
import json
from pathlib import Path

from chatbot.rag import ask_question


TEST_FILE = Path("evaluation/questions.json")


def main():

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            "Evaluation questions file not found."
        )

    tests = json.loads(
        TEST_FILE.read_text(encoding="utf-8")
    )

    for number, test in enumerate(tests, start=1):

        result = ask_question(test["question"])

        print("\n" + "=" * 60)

        print(f"Test {number}")
        print("Question:", test["question"])

        print("\nExpected Answer:")
        print(test["expected_answer"])

        print("\nGenerated Answer:")
        print(result["answer"])

        print("\nRetrieved Sources:")

        for source in result["sources"]:
            print(source)

        print("\nReview the answer manually.")


if __name__ == "__main__":
    main()
