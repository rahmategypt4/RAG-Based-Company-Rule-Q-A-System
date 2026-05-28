import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_aws import BedrockLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def hr_index():
    data_load = PyPDFLoader('https://www.mhlw.go.jp/content/001620507.pdf')
    data_split = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=100
    )
    data_embeddings = BedrockEmbeddings(
        credentials_profile_name='default',
        model_id='amazon.titan-embed-text-v1'
    )
    docs = data_load.load()
    chunks = data_split.split_documents(docs)
    db_index = FAISS.from_documents(chunks, data_embeddings)
    return db_index

def hr_llm():
    llm = BedrockLLM(
        credentials_profile_name='default',
        model_id='anthropic.claude-v2',
        model_kwargs={
            "max_tokens_to_sample": 3000,
            "temperature": 0.1,
            "top_p": 0.9
        }
    )
    return llm

def hr_rag_response(index, question):
    rag_llm = hr_llm()
    retriever = index.as_retriever()
    prompt = PromptTemplate.from_template(
        "Answer the question based on the context below.\n\nContext: {context}\n\nQuestion: {question}"
    )
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | rag_llm
        | StrOutputParser()
    )
    return chain.invoke(question)