from langchain_community.document_loaders import PyPDFLoader

def read_documents(path):
    if path.lower().endswith(".pdf"):
        loader = PyPDFLoader(path)
        documents = loader.load()
        return documents
    #else:

documents = read_documents("Montin_thesis.pdf")
print(len(documents))
print(documents[0].page_content)
print(documents[0].metadata)