#1. Import OS, Document Loader, Text Splitter, Bedrock Embeddings, Vector DB, VectorStoreIndex, Bedrock-LLM
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
#from langchain_community.indexes import VectorstoreIndexCreator
#from langchain.indexes import VectorstoreIndexCreator
from langchain_aws import BedrockLLM

data_load=PyPDFLoader('https://www.mhlw.go.jp/content/001620507.pdf')
data_test=data_load.load_and_split()
print(len(data_test))
print(data_test[0])