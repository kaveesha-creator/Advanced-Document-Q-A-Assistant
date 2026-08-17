import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title='Advanced Document Q&A Assistant',
    page_icon='🤖',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.title("📄 Advanced Document Q&A Assistant with Chat History")
st.write("Upload your PDF document and chat with it using AI agentic workflows.")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

uploaded_file = st.sidebar.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:
    with open("Temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    loader = PyPDFLoader("Temp.pdf")
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    st.sidebar.success(f"Loaded {len(chunks)} document chunks.")
    
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever()
    
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    llm = ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0.3,
        max_retries=3,
        api_key="Enter Your API Key here"
    )

    template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    user_query = st.chat_input("Ask a question about your PDF:")
    if user_query:
        with st.spinner("Thinking..."):
            response = rag_chain.invoke(user_query)
            st.write(response)
else:
    st.info("👈 Please upload a PDF file from the sidebar to start chatting.")