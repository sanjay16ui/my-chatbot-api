
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline

app = Flask(__name__)
CORS(app)  # Allows your frontend to talk to this API

# Load the QA model
print("Loading model...")
qa_pipeline = pipeline(
    "question-answering",
    model="deepset/roberta-base-squad2"
)
print("Model ready!")

# =============================================
# PASTE YOUR WEBSITE CONTENT HERE (between the triple quotes)
# =============================================
WEBSITE_CONTEXT = """
Your company name is Example Corp.
We offer web design, SEO, and digital marketing services.
Our pricing starts at $500 for basic packages.
Contact us at hello@example.com or call 555-1234.
We are located in Singapore.
Our team has 10 years of experience.
"""

@app.route('/ask', methods=['POST'])
def ask():
    data = request.json
    question = data.get('question', '')
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
    
    try:
        result = qa_pipeline(
            question=question,
            context=WEBSITE_CONTEXT
        )
        return jsonify({
            "answer": result['answer'],
            "confidence": round(result['score'], 4)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "running"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
