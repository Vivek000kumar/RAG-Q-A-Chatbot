import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
hf_token = os.getenv("HF_TOKEN")

st.set_page_config(page_title="RAG Document Q&A", page_icon="📄")
st.title("RAG Document Q&A | Groq + Llama3.1 + Hugging Face Embeddings")

if not groq_api_key or not hf_token:
    st.error("Missing API keys! Please ensure both GROQ_API_KEY and HF_TOKEN are set in your environment variables or .env file.")
    st.stop()

os.environ["GROQ_API_KEY"] = groq_api_key
os.environ["HF_TOKEN"] = hf_token

llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context:
    <context>
    {context}
    </context>
    Question: {input}
    Provide the most accurate and concise answer possible.
    """
)

def create_vector_embedding():
    if "vectors" not in st.session_state:
        try:
            st.session_state.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.loader = PyPDFDirectoryLoader("research_papers")
            st.session_state.docs = st.session_state.loader.load()
            st.write(f"Loaded {len(st.session_state.docs)} documents from 'research_papers'.")
            if not st.session_state.docs:
                st.error("No PDF documents found. Please add some to the 'research_papers' folder.")
                return
            st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs)
            if not st.session_state.final_documents:
                st.error("No readable text extracted from the PDFs.")
                return
            st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
            st.success("Vector Database created successfully!")
        except Exception as e:
            st.error(f"Error creating vector embeddings: {str(e)}")

user_prompt = st.text_input("Enter your question:")

if st.button("Create Document Embedding"):
    create_vector_embedding()

if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("Please click 'Create Document Embedding' first.")
    else:
        try:
            document_chain = create_stuff_documents_chain(llm, prompt)
            retriever = st.session_state.vectors.as_retriever()
            retrieval_chain = create_retrieval_chain(retriever, document_chain)
            start = time.process_time()
            response = retrieval_chain.invoke({'input': user_prompt})
            end = time.process_time()
            st.write(f"Response time: {round(end - start, 2)} seconds")
            st.subheader("Answer:")
            st.write(response['answer'])
            with st.expander("Document Similarity Search"):
                for i, doc in enumerate(response['context']):
                    st.markdown(f"Document {i+1}:")
                    st.write(doc.page_content)
                    st.write('---')
        except Exception as e:
            st.error(f"Error during retrieval or LLM response: {str(e)}")
