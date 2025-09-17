import streamlit as st
import pdfplumber
import pandas as pd
import os
import shutil
import chromadb

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain.schema import Document

def read_pdf(file_path):
    all_text = ""
    table_frames = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                all_text += content + "\n"

            tables = page.extract_tables()
            for tbl in tables:
                if tbl and len(tbl) > 1:
                    headers = tbl[0]
                    body = tbl[1:]
                    df = pd.DataFrame(body, columns=headers)
                    table_frames.append(df)

    table_df = pd.concat(table_frames, ignore_index=True) if table_frames else None
    return table_df, all_text



def read_excel(file_path):
    df = pd.read_excel(file_path)
    return df, df.to_csv(index=False)



def create_vector_store(text_content):
    if os.path.exists("finance_db"):
        try:
            client = chromadb.PersistentClient(path="finance_db")
            client.reset()
        except Exception:
            pass
        finally:
            shutil.rmtree("finance_db", ignore_errors=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    parts = splitter.split_text(text_content)
    docs = [Document(page_content=p) for p in parts]

    embedder = OllamaEmbeddings(model="nomic-embed-text")
    db = Chroma.from_documents(docs, embedder, persist_directory="finance_db")
    return db


def build_chat_chain(db):
    retriever = db.as_retriever(search_kwargs={"k": 3})
    llm = OllamaLLM(model="mistral")
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a financial expert. Use only the provided context to answer.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=False
    )
    return chain


st.set_page_config(page_title="Finance Doc Q&A", layout="wide")
st.title("📑 Financial Document Q&A Assistant")

uploaded = st.file_uploader("Upload a PDF or Excel financial file", type=["pdf", "xlsx"])

if uploaded:
    with st.spinner("Analyzing document..."):
        os.makedirs("tmp", exist_ok=True)
        saved_path = os.path.join("tmp", uploaded.name)
        with open(saved_path, "wb") as f:
            f.write(uploaded.read())

        if uploaded.name.endswith(".pdf"):
            table_df, text_data = read_pdf(saved_path)
        else:
            table_df, text_data = read_excel(saved_path)

        if not text_data.strip():
            st.error("No text could be extracted from the file.")
        else:
            if table_df is not None:
                st.subheader("📋 Extracted Table Data")
                st.dataframe(table_df)

            db = create_vector_store(text_data)
            chat_chain = build_chat_chain(db)

            if "chat_log" not in st.session_state:
                st.session_state.chat_log = []

            st.success("✅ Document ready! Ask questions below.")
            user_q = st.text_input("Your question:")

            if user_q:
                with st.spinner("Thinking..."):
                    result = chat_chain({"question": user_q})
                    reply = result["answer"]
                    st.session_state.chat_log.append((user_q, reply))

                for q, a in st.session_state.chat_log:
                    st.markdown(f"**You:** {q}")
                    st.markdown(f"**Assistant:** {a}")
