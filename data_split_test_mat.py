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
data_split=RecursiveCharacterTextSplitter(separators=["\n\n","\n"," ",""], chunk_size=10,chunk_overlap=10)
data_sample='This course is built for developers who want to transition into AI engineering roles and need a single, practical path that covers LLM concepts, RAG pipelines, agents, evaluation, and deployment. Every module ties skills directly to what AI engineer roadmaps and job descriptions list as must-have capabilities in 2026.'
data_split_test=data_split.split_text(data_sample)
print(data_split_test)