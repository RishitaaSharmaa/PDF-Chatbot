from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader


load_dotenv()
os.environ['HF_TOKEN']=os.getenv("HF_TOKEN")

embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
api_key=os.getenv("GROQ_API")

llm=ChatGroq(api_key=api_key,model="gemma2-9b-it")

st.title("Conversational RAG with PDF uploads")
st.write("Upload your PDFs and ask me anything!")

session_id=st.text_input("Session_id",value="Default_session")

if 'store' not in st.session_state:
    st.session_state.store={}

uploaded_files=st.file_uploader("Choose a file",type="pdf",accept_multiple_files=True)

if uploaded_files:
    documents=[]
    for uploaded_file in uploaded_files:
        tempdf=f"./temp.pdf"
        with open(tempdf,'wb') as file:
            file.write(uploaded_file.getvalue())
            file_name=uploaded_file.name
        loader=PyPDFLoader(tempdf)
        docs=loader.load()
        documents.extend(docs)

        text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits=text_splitter.split_documents(documents)
        vectorstore=Chroma.from_documents(documents=splits,embedding=embeddings)
        retriever=vectorstore.as_retriever()

        contextualized_q_sytem_prompt=(
            "Given a chat history and the latest user question"
            "which might reference context in the chat history, "
            "formualte a standalone question which can be understood " 
            "without the chat history. Do not answer the question, "
            "just reformulate it if needed and otherwise return it as it is. "
        )
        contextualized_q_prompt= ChatPromptTemplate.from_messages(
            [
                ("system",contextualized_q_sytem_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}")
            ]
        )
        history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualized_q_prompt)

        system_prompt=(
            "You are an assistant for question and answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise. "
            "\n \n"
            "{context}"
        )
        qna_prompt=ChatPromptTemplate.from_messages(
            [
                ("system",system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human","{input}")
            ]
        )
        question_answerchain=create_stuff_documents_chain(llm,qna_prompt)
        rag_chain=create_retrieval_chain(history_aware_retriever,question_answerchain)

        def get_session_history(session:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()
            return st.session_state.store[session_id]
        
        conversational_rag=RunnableWithMessageHistory(
            rag_chain,get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )
        user_input=st.text_input("Your question:")
        if user_input:
            session_history=get_session_history(session_id)
            response=conversational_rag.invoke(
                {"input":user_input},
                config={
                    "configurable":{"session_id":session_id}
                },
            )
            st.success(f"Assistant: {response['answer']}")
