import boto3
import os 
import json
import tempfile
from langchain_aws import BedrockEmbeddings
from langchain_aws import ChatBedrock
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


bedrock = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1"
)

bedrock_embed=BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    client=bedrock
)

def data_ingestion(uploaded_files):
    documents=[]

    with tempfile.TemporaryDirectory() as temp_dir:
        for uploaded_file in uploaded_files:
            file_path=os.path.join(temp_dir, uploaded_file.name)

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        loader=PyPDFDirectoryLoader(temp_dir)
        documents=loader.load()

    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=250
    )

    docs=text_splitter.split_documents(documents)
    return docs



def vector_store(docs):
    vector_faiss=FAISS.from_documents(
        docs,
        bedrock_embed
    )
    vector_faiss.save_local("faiss_index")

def get_claude_llm():
    #claude model
    llm=ChatBedrock(
        model_id="anthropic.claude-3-5-haiku-20241022-v1:0",
        client=bedrock,
            model_kwargs={
            "max_tokens":512,
            "temperature":0.7,
            "top_p":0.9
        }
    )
    return llm


def get_llama3_llm():
    #llama3 model
    llm=ChatBedrock(
        model_id="meta.llama3-1-8b-instruct-v1:0",
        client=bedrock,
            model_kwargs={
            "max_tokens":512,
            "temperature":0.7,
            "top_p":0.9
        }
    )
    return llm

PROMPT = ChatPromptTemplate.from_template(
    """
    Use the following pieces of context to answer the question below.
    Provide a concise answer but include a detailed explanation
    of around 250 words. If the answer is not present in the context,
    say you don't know and do not make up an answer.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)


def get_response_llm(llm,vector_faiss,query):
    retriever = vector_faiss.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    rag_chain = (
        {
            "context":retriever,
            "question":RunnablePassthrough()
        }
        |PROMPT
        |llm
        |StrOutputParser()
    )
    answer=rag_chain.invoke(query)
    return answer


def main():
    st.set_page_config(page_title="IntelFlow – PDF Intelligence", layout="wide",page_icon="💎")
    st.header("⚡IntelFlow: Chat with Your PDFs using AWS Bedrock")



    user_question=st.text_input("Ask a Question from the PDF Files")

    with st.sidebar:
        uploaded_files=st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

        if st.button("Create / Update Vector Store"):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("Processing PDFs..."):
                    docs = data_ingestion(uploaded_files)
                    vector_store(docs)
                    st.success("Vector store updated successfully")


    if st.button("Claude Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local("faiss_index", bedrock_embed, allow_dangerous_deserialization=True)
            llm=get_claude_llm()
            
        
            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")

    if st.button("Llama3 Output"):
        with st.spinner("Processing..."):
            faiss_index = FAISS.load_local("faiss_index", bedrock_embed, allow_dangerous_deserialization=True)
            llm=get_llama3_llm()

            st.write(get_response_llm(llm,faiss_index,user_question))
            st.success("Done")


if __name__ == "__main__":
    main()
