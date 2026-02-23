from flask import Flask, request, render_template_string
import os

# LangChain v1 imports
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

app = Flask(__name__)

# ----------------------------
# Load Embeddings
# ----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load FAISS Vectorstore
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_PATH = os.path.join(BASE_DIR, "medical_faiss_index")

vectorstore = FAISS.load_local(
    FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ----------------------------
# Load Ollama LLM
# ----------------------------
llm = OllamaLLM(model="phi3:mini")  # use "tinyllama" if RAM issue

# ----------------------------
# Prompt Template
# ----------------------------
prompt = ChatPromptTemplate.from_template("""
You are a professional medical assistant.

Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Provide a clear explanation.

Add disclaimer:
"This information is for educational purposes only and not medical advice."
""")

# ----------------------------
# Helper to format documents
# ----------------------------
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ----------------------------
# Modern LCEL RAG Chain
# ----------------------------
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ----------------------------
# Simple HTML UI
# ----------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Medical AI Chatbot</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: linear-gradient(135deg, #4e73df, #1cc88a);
            display: flex;
            justify-content: center;
            align-items: center;
            height: 100vh;
            margin: 0;
        }

        .chat-container {
            background: white;
            width: 600px;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0px 10px 25px rgba(0,0,0,0.2);
        }

        h2 {
            text-align: center;
            color: #4e73df;
        }

        input[type="text"] {
            width: 75%;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid #ddd;
            font-size: 14px;
        }

        button {
            padding: 10px 15px;
            background: #4e73df;
            border: none;
            color: white;
            border-radius: 8px;
            cursor: pointer;
            font-weight: bold;
        }

        button:hover {
            background: #2e59d9;
        }

        .response-box {
            margin-top: 20px;
            padding: 15px;
            background: #f8f9fc;
            border-radius: 8px;
            min-height: 80px;
        }

        .typing {
            color: gray;
            font-style: italic;
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <h2>🩺 Medical AI Chatbot</h2>

        <form method="POST">
            <input type="text" name="query" placeholder="Ask a medical question..." required>
            <button type="submit">Ask</button>
        </form>

        <div class="response-box">
            {% if response %}
                {{ response }}
            {% else %}
                <span class="typing">Your answer will appear here...</span>
            {% endif %}
        </div>
    </div>
</body>
</html>
"""

# ----------------------------
# Routes
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    response = ""
    if request.method == "POST":
        query = request.form["query"]
        response = rag_chain.invoke(query)
    return render_template_string(HTML_TEMPLATE, response=response)

# ----------------------------
# Run App
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)