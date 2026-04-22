''' 
First of all what is RAG?

Retrieval Augmented Generation is a method where we combine LLMs with a retrieval system.
This retrieval system can search through vast sources of external information - like documents,
databases, or knowledge bases whenever the LLM needs additional knowledge to give you better
answers. At the same time, it also makes sure the LLM is not overloaded with bigger prompts.

Now, another important term and needed term is tokens. What are tokens?

In the context of language models, a token is a unit of text that the LLM model processes.
Tokens can be as short as one character or as long as one word, depending on the language
and structure of the text.Understanding tokens are crucial because LLMs have a limit on how many tokens they can
handle at once, referred to as the "context window." This means that if we have a PDF that's 10 million tokens long, we can't feed it to the model
in one go. The solution to this is chunking.This is why we need an ingestion pipeline. 
An ingestion pipeline is a process that takes raw data, processes it, and prepares it for use in a RAG system. 
The main steps in an ingestion pipeline typically include: chunking 1k tokens into 10000 chunks for example and then converting that into 2000 vector embeddings.
then this is all stored in a vector database like ChromaDB, which allows for efficient retrieval of relevant information when the LLM needs it.
This is where the second part of the RAG system comes in, the retrieval system. 
The retrieval system is responsible for searching through the vector database to find relevant information based on the user's query. 
It uses techniques like cosine similarity to compare the query with the stored embeddings and retrieves the most relevant chunks of information. 
This retrieved information is then fed back into the LLM to generate a more informed and accurate response to the user's query.

what are embeddings?
A vector embedding is a mathematical representation of words, sentences or even images
For example, the word "cat" can have a vector embedding that can look something like
[34, 21, 7.5] So this is the computer's way of making sense of the word "cat"
basically each of these numbers can represent a certain aspect of the word "cat" such as "small", "furry", "domestic" etc.

Popular Embedding Models

There are many embedding model providers out there, but let's focus on the most popular ones
you'll encounter:

OpenAI (Most Popular Choice):
- text-embedding-3-small: 1536 dimensions (default) - Great for most use cases (Can reduce to: 512,
1024, or any size ≤1536)
- text-embedding-3-large: 3072 dimensions (default) - Best performance, but costs more (Can reduce
to: 256, 512, 1024, 1536, or any size ≤3072)

- Both models let you reduce dimensions to save storage costs without losing much quality

Other Notable Players:
- Cohere: Strong multilingual support, good for international applications
- Voyage AI: Often performs well in benchmarks

'''

'''
STEPS:
1. install langchain through terminal: pip install langchain
(LangChain is a framework that orchestrates large language models with tools, memory, and data pipelines to build complex AI applications.)
2. pip install dotenv (is a small library that helps you load environment variables from a .env file into your application.)
3. insall langchain_text_splitters (langchain_text_splitters from LangChain is a module that splits large text into smaller, structured chunks so LLMs can process and retrieve them efficiently.
4.)pip install langchain_community
   (langchain_community (from LangChain) is a module that provides community-built integrations for external tools, APIs, and data sources.)
5.)pip install langchain_openai
    (langchain_openai is a module from LangChain that provides integration with OpenAI's language models, allowing you to easily use their capabilities in your applications.)
6.) pip install langchain_chroma
    (langchain_chroma is a module from LangChain that provides integration with Chroma, a vector database for efficient storage and retrieval of embeddings.)
7.) CHANGED: pip install langchain_huggingface sentence-transformers
    (sentence-transformers is a free library that runs embedding models locally on your own computer — no API key needed, no cost.
    langchain_huggingface is the LangChain module that connects to it.
    The model we use is "all-MiniLM-L6-v2" — it is small, fast, and good enough for most RAG use cases.)
'''
import os 
import shutil
#what os? basically import os says:bring in the OS module so I can interact with the operating system
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter # CharacterTextSplitter is a class from the langchain_text_splitters module that splits text into smaller chunks based on character count, allowing for efficient processing and retrieval by language models.
# CHANGED: Replaced OpenAIEmbeddings with HuggingFaceEmbeddings.
# HuggingFaceEmbeddings runs a free embedding model locally on your machine using the sentence-transformers library.
# This means no API key is needed and it costs nothing — the model just downloads once and runs on your computer.
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma # Chroma is a vector database that allows for efficient storage and retrieval of embeddings, making it an essential component in a RAG system for managing and accessing large amounts of information based on similarity.
from dotenv import load_dotenv # load_dotenv is a function from the dotenv library that loads environment variables from a .env file into the application's environment, allowing you to securely manage sensitive information like API keys without hardcoding them in your code.

load_dotenv()

def load_documents(docs_path="docs"):
    """Load all text and PDF files from the docs directory"""
    print(f"Loading documents from {docs_path}...")

    # Check if docs directory exists
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"The directory {docs_path} does not exist. Please create it and add your files.")

    # Load all .txt and .pdf files from the docs directory
    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()

    # Process PDF files with PyPDFLoader (more robust for large PDFs in RAG ingestion)
    for pdf_file in [f for f in os.listdir(docs_path) if f.endswith(".pdf")]:
        pdf_path = os.path.join(docs_path, pdf_file)
        pdf_docs = PyPDFLoader(pdf_path).load()
        documents.extend(pdf_docs)

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt or .pdf files found in {docs_path}. Please add your documents.")

    for i, doc in enumerate(documents[:2]):  # Show first 2 documents 
# whats i? i is the index of the document in the list, starting from 0. So for the first document, i will be 0, for the second document, i will be 1, and so on. The enumerate function allows us to loop through the documents while also keeping track of their index.
# whats enumerate? enumerate is a built-in Python function that takes an iterable (like a list) and returns an iterator that produces pairs of index and value for each item in the iterable. In this case, it allows us to loop through the documents while also keeping track of their index, which we can use for printing or other purposes.
# whats an iterable? An iterable is any Python object that can be looped over (iterated over) using a for loop. Examples of iterables include lists, tuples, strings, and dictionaries. In this case, the documents variable is likely a list of document objects, which is an iterable that we can loop through using the for loop and enumerate function.        
        print(f"\nDocument {i+1}:") #why are we doing i+1? Because i starts from 0, so to display the document number in a more human-friendly way (starting from 1), we add 1 to the index i when printing the document number.
        #if we do i+1 wont it just become 2? No, it won't just become 2. The i variable is the index of the document in the list, and it will take on values starting from 0 for the first document, 1 for the second document, and so on. When we do i+1, we are simply adjusting the index to display the document number in a more human-friendly way. So for the first document (i=0), it will print "Document 1", for the second document (i=1), it will print "Document 2", and so on.
        #so i is adding 1 in a loop? Yes, in this context, i is the index of the document in the loop, and by adding 1 to it when printing, we are adjusting the index to display the document number starting from 1 instead of 0. So as we loop through the documents, i will take on values 0, 1, 2, etc., and by adding 1 to it when printing, we will see "Document 1", "Document 2", "Document 3", and so on in the output.
        print(f"  Source: {doc.metadata['source']}")# whats metadata? Metadata is data that provides information about other data. In this context, doc.metadata is likely a dictionary that contains additional information about the document, such as its source, author, creation date, etc. The line print(f"  Source: {doc.metadata['source']}") is accessing the 'source' key in the metadata dictionary to display the source of the document in the output.
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")#whats preview here? 100? The preview shows the first 100 characters of the document content. This is done by slicing the page_content string with [:100], which means "take the characters from the start up to (but not including) the 100th character". The "..." at the end indicates that this is just a preview and there is more content in the document.    
        print(f"  metadata: {doc.metadata}") # we alr called metadata but here we are printing the whole metadata dictionary for the document, which may include various pieces of information about the document such as its source, author, creation date, etc. This can be useful for debugging or understanding the context of the document in the RAG system.

    return documents # The return statement is used to exit a function and return a value to the caller. In this case, the function load_documents is returning the list of document objects that were loaded from the specified directory. This allows other parts of the code to access and use the loaded documents for further processing in the RAG system.
#rerun is different from break function? Yes, rerun and break are different functions in programming because they serve different purposes. The break function is used to exit a loop prematurely when a certain condition is met, while the rerun function is not a standard function in most programming languages and may refer to different things depending on the context. In some cases, rerun might be used to indicate that a certain block of code should be executed again, but it is not a built-in function like break. The break function is commonly used in loops to control the flow of execution, while rerun would depend on the specific implementation or context in which it is used.

def split_documents(documents, chunk_size=1000, chunk_overlap=0, verbose=False):
    # why is overlap 0? The chunk_overlap parameter is set to 0 by default, which means that when the documents are split into chunks, there will be no overlap between the chunks. This means that each chunk will contain a distinct portion of the document without any shared content between adjacent chunks. Setting chunk_overlap to a value greater than 0 would allow for some overlap between the chunks, which can be useful in certain cases to ensure that important context is not lost when splitting the documents. However, in this case, it is set to 0 to create non-overlapping chunks of the specified size.
    """Split documents into smaller chunks with no overlap""" 
    print("Splitting documents into chunks...")
    
    text_splitter = CharacterTextSplitter( # whats the diff between split and chunk? In this context, "split" refers to the process of dividing a larger document into smaller pieces, while "chunk" refers to the individual pieces that result from the splitting process. The CharacterTextSplitter is a class that takes a document and splits it into smaller chunks based on character count. Each chunk is a portion of the original document that can be processed independently by the RAG system. So, when we say "split documents into chunks," we are describing the action of taking a larger document and breaking it down into smaller, manageable pieces (chunks) for further processing.
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    
    chunks = text_splitter.split_documents(documents)
    
    if chunks:
        print(f"Created {len(chunks)} chunks total.")
        if verbose:
            for i, chunk in enumerate(chunks[:5]):
                print(f"\n--- Chunk {i+1} ---")
                print(f"Source: {chunk.metadata['source']}")
                print(f"Length: {len(chunk.page_content)} characters")
                print(f"Content:")
                print(chunk.page_content)
                print("-" * 50) # why we times by 50? The line print("-" * 50) is a common way to create a visual separator in the output. By multiplying the string "-" by 50, it creates a line of 50 dashes, which can help to visually distinguish between different chunks of content in the output. This makes it easier for the reader to identify where one chunk ends and the next one begins when looking at the printed output.
            
            if len(chunks) > 5:# why less than 5? This checks if there are more than 5 chunks total. If there are, it prints a message telling you how many additional chunks exist beyond the first 5 that were already previewed. It is not saying the chunks are less than 5 - it is saying "if there are MORE than 5, tell the user how many extra ones there are that we did not print."
                print(f"\n... and {len(chunks) - 5} more chunks")
    
    return chunks

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    # how is this vector store created? The create_vector_store function creates a vector store using ChromaDB by taking the chunks of text and generating embeddings for them using the embedding model. The function then initializes a Chroma vector store with the generated embeddings and persists it to the specified directory. This allows for efficient storage and retrieval of the chunks based on their vector representations, which can be used in a RAG system for retrieving relevant information when needed.
    """Create and persist ChromaDB vector store"""

    print("Creating embeddings and storing in ChromaDB...")

    # CHANGED: Replaced OpenAIEmbeddings with HuggingFaceEmbeddings.
    # "all-MiniLM-L6-v2" is a free, small, and fast embedding model that runs entirely on your computer.
    # The first time you run this it will download the model (~90MB). After that it runs instantly from your machine.
    # model_kwargs={"device": "cpu"} tells it to run on your CPU (no GPU needed).
    # encode_kwargs={"normalize_embeddings": True} makes sure all vectors are scaled to the same size,
    # which is important for cosine similarity to work correctly when searching later.
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # Create ChromaDB vector store
    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory, 
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")
    
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")
    
    # Define paths
    docs_path = "docs"
    persistent_directory = "db/chroma_db"
    
    # Check if vector store already exists
    # FIX 5: Added a force_reingest parameter so you can bypass the early return and re-process documents if needed
    # Previously if the db folder existed, it would always skip ingestion with no way to force a rebuild
    force_reingest = True # Rebuild so newly added docs (including PDFs) are indexed.
    if os.path.exists(persistent_directory) and not force_reingest:
        print("Vector store already exists. No need to re-process documents.")
        
        # CHANGED: Replaced OpenAIEmbeddings with HuggingFaceEmbeddings here too so loading the existing
        # vector store uses the same embedding model that was used to create it. They must always match.
        embedding_model = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model, 
            collection_metadata={"hnsw:space": "cosine"}
        )
        print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
        return vectorstore
    
    if force_reingest and os.path.exists(persistent_directory):
        print(f"Force re-ingest enabled. Removing old vector store at {persistent_directory}...")
        shutil.rmtree(persistent_directory)

    print("Initializing vector store...\n")
    
    # Step 1: Load documents
    documents = load_documents(docs_path)  

    # Step 2: Split into chunks
    chunks = split_documents(documents, verbose=False)
    
    # Step 3: Create vector store
    vectorstore = create_vector_store(chunks, persistent_directory)
    
    print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore


if __name__ == "__main__":
    main()
