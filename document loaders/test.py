from langchain_community.document_loaders import TextLoader

data = TextLoader("document loaders/test.txt")

print(data.load())