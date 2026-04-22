import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

PERSISTENT_DIRECTORY = "db/chroma_db"


def get_vectorstore(persist_directory: str = PERSISTENT_DIRECTORY) -> Chroma:
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(
            f"Vector store not found at '{persist_directory}'. Run ingestion pipeline first."
        )

    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )


def answer_query(query: str, k: int = 5) -> str:
    db = get_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(query)

    if not relevant_docs:
        return "I couldn't find relevant context in the indexed documents."

    combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents.
If you can't find the answer in the documents, say:
"I don't have enough information to answer that question based on the provided documents."
"""

    model = ChatGroq(model="llama-3.3-70b-versatile")
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]
    result = model.invoke(messages)
    return result.content


def main():
    query = input("Ask your question about documents in docs/: ").strip()
    if not query:
        print("Please enter a non-empty question.")
        return

    answer = answer_query(query)
    print("\n--- Generated Response ---")
    print(answer)


if __name__ == "__main__":
    main()

