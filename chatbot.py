
import fitz
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PDF_FILE = Path(__file__).parent / "2-ton-blue-star-d-series-split-ac.pdf"

def load_manual():
    if not PDF_FILE.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_FILE}")

    doc = fitz.open(PDF_FILE)
    chunks = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = re.sub(r"\s+", " ", text).strip()

        if text:
            # Split long pages into smaller sections
            words = text.split()

            for i in range(0, len(words), 180):
                chunk = " ".join(words[i:i + 180])

                chunks.append({
                    "text": chunk,
                    "page": page_number
                })

    return chunks


def create_search_engine(chunks):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform(
        [chunk["text"] for chunk in chunks]
    )

    return vectorizer, vectors


def get_answer(question, chunks, vectorizer, vectors):
    query_vector = vectorizer.transform([question])

    scores = cosine_similarity(query_vector, vectors)[0]

    best_indices = scores.argsort()[-3:][::-1]

    if scores[best_indices[0]] < 0.05:
        return "Sorry, I couldn't find this information in the Blue Star manual."

    answer = []

    for index in best_indices:
        if scores[index] >= 0.05:
            answer.append(
                f"{chunks[index]['text']}\n"
                f"Source: Page {chunks[index]['page']}"
            )

    return "\n\n".join(answer)


def main():
    print("\n❄ BLUE STAR AC MANUAL ASSISTANT ❄")
    print("----------------------------------")
    print("Loading manual...")

    chunks = load_manual()

    if not chunks:
        print("No readable content found in PDF.")
        return

    vectorizer, vectors = create_search_engine(chunks)

    print("Manual loaded successfully!")
    print("\nAsk anything about your Blue Star AC.")
    print("Type 'exit' to close.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            print("\nThank you! Stay cool ❄")
            break

        if not question:
            continue

        answer = get_answer(
            question, chunks, vectorizer, vectors
        )

        print("\nBlue Star Bot:", answer)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
