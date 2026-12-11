from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.vectorstores import FAISS


def read_documents(path):
    if path.lower().endswith(".pdf"):
        loader = PyPDFLoader(path)
        documents = loader.load()
        return documents


def text_splitter(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size= 1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    #for i, chunk in enumerate(chunks[:5]):
     #   print(f"\n--- CHUNK {i} ---")
      #  print("Page:", chunk.metadata["page"])
       # print("Length:", len(chunk.page_content))
       # print(chunk.page_content)
    return chunks

def create_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings

def create_vector_store(chunks, embedding_model):
    """FAISS builds an index that lets us search for vectors close to a query vector without manually comparing every document."""
    vector_store = FAISS.from_documents(documents=chunks, embedding = embedding_model)
    return vector_store
    

if __name__ == "__main__":
    documents = read_documents("Montin_thesis.pdf")
    chunks = text_splitter(documents)
    embedding_model = create_embedding_model()
    vector_store = create_vector_store(chunks, embedding_model)


