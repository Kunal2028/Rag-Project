from langchain_community.document_loaders import PyPDFLoader

data = PyPDFLoader("document loaders/OOPS_Notes.pdf")
docs = data.load()
print(len(docs))