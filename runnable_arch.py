from PyPDF2 import PdfReader
from langchain_community.embeddings import OllamaEmbeddings 
from langchain_community.vectorstores import FAISS
from langchain_core.documents.base import Document
import streamlit as st
import uuid
import re
import tempfile
import os
from typing import List
from typing_extensions import TypedDict
from langgraph.graph import START, END, StateGraph
from langchain_classic.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.chat_models import ChatOllama
from langchain_core.documents.base import Document
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import JsonOutputParser
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

def build_docs(chunks, pdf_name):
    doc_list = []
    for chunk in chunks:

        # Append the document with metadata (PDF name)
        doc_list.append(Document(metadata = {"source_document": pdf_name},page_content=chunk.text))

    return doc_list

def new_chunks(doc_list):
    # Initialize a text splitter with specified chunk size and overlap
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=1000, chunk_overlap=0, separators = ["\n","."]
    )# 800 100 ["\n","."]

    # Split the documents into chunks while preserving metadata
    doc_splits = text_splitter.split_documents(doc_list)

    return doc_splits

def get_vectordb(docs):
    embeddings = OllamaEmbeddings(model="llama3.3:70b")
    vectordb = FAISS.from_documents(
    documents=docs, embedding=embeddings)
    return vectordb

def init_retrieval_chain():
    llm = ChatOllama(model="llama3.3:70b", temperature=0.5)

    prompt_retrieve = PromptTemplate(
        template= """Given a chat history and the latest user question
        which might reference context in the chat history, 
        formulate a standalone question which can be understood 
        without the chat history. Do NOT answer the question, 
        just reformulate it if needed and otherwise return it as is.
        If the chat history is empty dont reformulate anything, just return the original question.
        ALWAYS provide the answer as plain text, do not use dictionaries or lists, just a string with the answer and no additional information.

        Latest User Question: {question}
        Chat History: {chat_history}
        """,
        input_variables=["question", "chat_history"]
    )

    context_retriever = prompt_retrieve | llm | StrOutputParser()

    return context_retriever

def init_multifile_query():
    llm = ChatOllama(model="llama3.3:70b", format = "json", temperature=0.5)

    prompt_retrieve = PromptTemplate(
        template= """You will be given a question, and your task is to break it down into sub-questions based on the distinct topics it covers.
        Guidelines:

            - Identify each unique topic in the question.
            - Generate exactly one sub-question per topic—do not combine multiple topics into a single question.
            - Do not generate comparative, relational, or multi-topic questions. Instead, focus on extracting independent aspects of each topic.
            - The sub-questions should be objective and specific, seeking precise information about each topic.
            - Assume you already have access to all relevant documents or data, so do not ask about their availability.

        Output Format:

        Return your response as a dictionary with the following structure:

            {{
            "questions": [
                "Sub-question 1",
                "Sub-question 2"
            ]
            }}

        Original Question:

        {original_query}
        """,
        input_variables=["original_query"]
    )

    context_retriever = prompt_retrieve | llm | JsonOutputParser()

    return context_retriever


def init_grader():
    llm = ChatOllama(model="llama3.3:70b", format="json", temperature=0.5)

    prompt_retrieve = PromptTemplate(
        template= """You will evaluate a snippet of text to determine whether it contains relevant information for answering a given question.
        Your task:

            Analyze the snippet to determine if it directly or indirectly contributes to answering the question.
            Return a dictionary with a key 'grade' and a value of 1 if relevant (directly or indirectly) or 0 if not relevant.

        Snippet: {excerpt}

        Question: {question}
        """,
        input_variables=["excerpt","question"]
    )

    grader = prompt_retrieve | llm | JsonOutputParser()
    return grader

def init_gen():
    prompt_gen = PromptTemplate(
        template="""
    You are answering a multi-hop question.

    First, reason step-by-step internally using the provided snippets:
    - Identify entities
    - Extract relevant facts
    - Connect facts logically

    Then output ONLY the final answer.

    Snippets:
    {documents}

    Question:
    {question}

    Final Answer:
    """,
        input_variables=["question", "documents"],
    )

    # LLM
    llm = ChatOllama(model="gpt-oss:120b", temperature=0.5)

    # Chain
    rag_chain = prompt_gen | llm | StrOutputParser()

    return rag_chain

def init_gen_sub():
    prompt_gen = PromptTemplate(
        template="""You are an assistant designed to answer questions based on snippets of text retrieved from documents.

        **Instructions:**
        - You must take into account that some snippets may not contain information relevant to answer the question, so just focus on the ones that do.
        - Combine information from all snippets where relevant, ensuring you address all distinct concepts or topics mentioned.
        - Your answer must cover all relevant details provided in the documents.
        - Ensure the response is fluent, accurate, and relevant.
        - Include as much detail as possible in your answer, make it as complete and detailed as possible.
        
        **Snippets:**
        {documents}
        
        **Question:**
        {question}

        **Your Answer:**
        """,
        input_variables=["question", "documents"],
    )

    # LLM
    llm = ChatOllama(model="deepseek-r1:70b", temperature=0.5)

    # Chain
    rag_chain = prompt_gen | llm | StrOutputParser()

    return rag_chain

def init_summary():
    prompt_gen = PromptTemplate(
        template="""
        Summarize the following text chunk taken from a document:
        
        {chunk}
        """,
        input_variables=["chunk"],
    )

    # LLM
    llm = ChatOllama(model="llama3.3:70b", temperature=0.5)

    # Chain
    rag_chain = prompt_gen | llm | StrOutputParser()

    return rag_chain

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        search: whether to add search
        documents: list of documents
    """

    question: str
    generation: str
    search: int
    chat_history: List[dict]
    documents: List[str]
    #sources: List[str]
    steps: List[str]

def retrieve(state):

    # Extract the relevant data from the state
    question = state["question"]
    chat_history = state["chat_history"]  # List of past interactions (Human, AI messages)

    llm = ChatOllama(model="gpt-oss:120b", temperature=0.5)
    grader = init_grader()
    rel_chunks = []
    
    mqr1 = MultiQueryRetriever.from_llm(
    retriever=retriever1, llm=llm, include_original=True
    )
    mqr2 = MultiQueryRetriever.from_llm(
    retriever=retriever2, llm=llm, include_original=True
    )
    
    bm25_retriever = BM25Retriever.from_documents(docs)
    
    ensemble_retriever = EnsembleRetriever(
    retrievers=[mqr1,mqr2,bm25_retriever])
    
    chunks = ensemble_retriever.invoke(question)
    print(chunks)
    
    for chunk in chunks:
        grade = grader.invoke({"excerpt":chunk, "question":question})
        if grade["grade"] == 1:
            rel_chunks.append(chunk)
            
    print(rel_chunks)
    
    if rel_chunks == []:
        
        cqgen = init_multifile_query()
        subqueries = cqgen.invoke(question)
        print(subqueries)
        generator = init_gen_sub()
        answers = []
        
        for query in subqueries["questions"]:
            chunks = ensemble_retriever.invoke(query)
            print(chunks)
        
            for chunk in chunks:
                grade = grader.invoke({"excerpt":chunk, "question":query})
                if grade["grade"] == 1:
                    rel_chunks.append(chunk)
            
            print(rel_chunks)

            answers.append(rmthink(generator.invoke({"documents": rel_chunks, "question": query})))

    steps = state["steps"]
    steps.append("retrieve_documents")
    
    return {"documents": rel_chunks, "question": question, "steps": steps}

def rmthink(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

def generate(state):

    question = state["question"]
    documents = state["documents"]
    chat_history = state["chat_history"]

    generator = init_gen()
    # reordering = LongContextReorder()
    # reordered_docs = reordering.transform_documents(documents)
    #documents = "\n\n".join([f"{i + 1}. {doc}" for i, doc in enumerate(documents[0])])
    generation = rmthink(generator.invoke({"documents": documents, "question": question}))
    print("generation complete")
    steps = state["steps"]
    #sources = state["sources"]
    steps.append("generate_answer")
    return {
        "documents": documents,
        "question": question,
        "generation": generation,
        #"sources": sources,
        "steps": steps,
    }

def predict_custom_agent_local_answer(user_question):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state_dict = st.session_state.graph.invoke(
        {"question": user_question, "chat_history": st.session_state.chat_history, "steps": []}, config
    )
    return {"response": state_dict["generation"], "steps": state_dict["steps"]}

def handle_userinput(user_question):

    response = predict_custom_agent_local_answer(user_question)["response"]

    st.session_state.chat_history.append({"Human": user_question, "AI": response})
    
    for message in st.session_state.chat_history:
        if message["Human"]:
            with st.chat_message("Human", avatar="https://i.ibb.co/6ZSnWJf/6596121.png"):
                st.write(message["Human"])
        if message["AI"]:
            with st.chat_message("AI", avatar="https://i.ibb.co/Ky3YgkT/imagem.png"):
                st.write(message["AI"])

st.header("Chat with your PDFs")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
    
with st.chat_message("AI", avatar="https://i.ibb.co/Ky3YgkT/imagem.png"):
    st.write('Hello there! Before Chatting, First Upload the PDF You Want to Chat With.')

user_question = st.chat_input("Please Ask SIRS a Question Related to the PDFs:")
if user_question:
    with st.spinner("Generating response..."):
        handle_userinput(user_question)

with st.sidebar:
    st.divider()
    st.subheader("Your documents")
    pdf_docs = st.file_uploader("Upload your PDFs here and click on 'Process'", type = ["pdf"], accept_multiple_files=True)

    if st.button("Process"):
        with st.spinner("Processing"):

            docs = []
            for pdf in pdf_docs:
                # Create a temporary file to save the uploaded PDF
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    # Write the uploaded file content to the temporary file
                    tmp_file.write(pdf.read())
                    tmp_file_path = tmp_file.name
                
                try:
                    # Process the PDF from the temporary file
                    elements = partition_pdf(filename=tmp_file_path)
                    chunks = chunk_by_title(elements, max_characters=1500)
                    docs += build_docs(chunks, pdf.name)
                finally:
                    # Clean up the temporary file
                    os.unlink(tmp_file_path)
            
            vdb = get_vectordb(docs)
            retriever1 = vdb.as_retriever(search_type="similarity")
            retriever2 = vdb.as_retriever(search_type="mmr")

            # Graph
            workflow = StateGraph(GraphState)

            # Define the nodes
            
            workflow.add_node("retrieve", retrieve)
            workflow.add_node("generate", generate)  # generate

            # Build graph with modified flow
            workflow.add_edge(START, "retrieve")
            workflow.add_edge("retrieve", "generate")
            workflow.add_edge("generate", END)

            st.session_state.graph = workflow.compile()