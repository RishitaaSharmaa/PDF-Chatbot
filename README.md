# 📄 PDF Chatbot 

This project is a **Conversational RAG (Retrieval-Augmented Generation) app** built with **Streamlit**, **LangChain**, **Groq LLMs**, and **HuggingFace embeddings**.  
It allows you to upload PDFs and **chat with them interactively**. The system retrieves context from your documents and generates concise answers while maintaining chat history.

---

## 🚀 Features
- 📂 Upload and process multiple PDFs  
- ✂️ Document chunking with **RecursiveCharacterTextSplitter**  
- 🔍 Embedding generation using **HuggingFace (all-MiniLM-L6-v2)**  
- 🗄️ Vector storage and retrieval with **ChromaDB**  
- 💬 Conversational context awareness with **LangChain’s RunnableWithMessageHistory**  
- ⚡ Answer generation powered by **Groq LLM (`gemma2-9b-it`)**  
- 🎨 Simple **Streamlit UI** for interactive Q&A  

---

## 🛠️ Tech Stack
- [Python](https://www.python.org/)  
- [Streamlit](https://streamlit.io/) – UI  
- [LangChain](https://www.langchain.com/) – RAG pipeline  
- [Chroma](https://www.trychroma.com/) – Vector database  
- [Hugging Face Embeddings](https://huggingface.co/)  
- [Groq API](https://groq.com/) – Fast inference LLMs  

