import os

from flask import Flask, jsonify, render_template, request

from chatbot import create_search_engine, get_answer, load_manual


app = Flask(__name__)


chunks = load_manual()
if chunks:
    vectorizer, vectors = create_search_engine(chunks)
else:
    vectorizer = None
    vectors = None


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("message", "")).strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if not chunks or vectorizer is None or vectors is None:
        return jsonify({"answer": "The Blue Star manual could not be loaded."})

    answer = get_answer(question, chunks, vectorizer, vectors)
    return jsonify({"answer": answer})


@app.get("/api/status")
def status():
    return jsonify({
        "ready": bool(chunks),
        "sections": len(chunks),
    })


if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", "5001")))
