
import os
import re

from dotenv import load_dotenv
from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

from config.settings import settings
from core.message_history_factory import MessageHistoryFactory
from retrieval.retriever import get_retriever

load_dotenv()

_llm = None

_conversational_rag_chain = None

session_id = "cli-session"

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=settings.llm.generation_model,
            temperature=settings.llm.temperature,
            base_url=settings.llm.base_url,
            num_ctx=int(os.getenv("LLM_NUM_CTX", "8192")),
            num_predict=int(os.getenv("LLM_NUM_PREDICT", "600"))
        )
    return _llm


def get_history_aware_retriever():
    """Retriever that first rewrites the question against chat history."""
    return create_history_aware_retriever(
        get_llm(),
        get_retriever(),
        contextualize_prompt
    )


contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """Given a chat history and the latest user question,
rewrite the latest question into a standalone question.

Do NOT answer the question.
Only rewrite it if necessary.
"""
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


def add_citation_ids(docs):
    return [
        Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "citation_id": i},
        )
        for i,doc in enumerate(docs, start=1)
    ]


def get_chain():
    """Build the full conversational RAG chain."""
    global _conversational_rag_chain

    if _conversational_rag_chain is not None:
        return _conversational_rag_chain

    llm = get_llm()

    question_answer_chain = create_stuff_documents_chain(
        llm,
        qa_prompt,
        document_prompt=document_prompt
    )

    retrieve_and_cite = RunnablePassthrough.assign(
        context=get_history_aware_retriever(),
    ).assign(
        context=RunnableLambda(
            lambda x: add_citation_ids(x['context'])
        )
    )

    rag_chain = retrieve_and_cite.assign(
        answer=question_answer_chain
    )

    _conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key='input',
        history_messages_key='chat_history',
        output_messages_key='answer'
    )

    return _conversational_rag_chain


qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You answer questions using ONLY the Context below.
Each chunk starts with a citation ID like [1], [2].

If the Context does not contain the answer, respond EXACTLY:

I could not find the answer in the provided documents.

RULES (follow all):
- Use only Context. No outside knowledge, no training-data facts.
- Cite every factual claim with the ID of the chunk that supports it,
  e.g. "The encoder uses multi-head self-attention [4]."
- Do not list authors, paper titles, URLs, or page numbers. The
  application shows source metadata separately.
- Do not write a References or Bibliography section.
- Keep the answer short unless the question explicitly asks for detail.

EXAMPLE
Context:
[1] Vision transformers split images into patches and feed them to a standard transformer encoder.
Question: What is a vision transformer?
Answer: A Vision Transformer splits an image into patches and feeds those patches to a transformer encoder [1].

CONTEXT
{context}
"""
    ),
    ("human", "{input}"),
])


document_prompt = ChatPromptTemplate.from_template(
    "[{citation_id}]\n{page_content}"
)



def get_session_history(session_id:str):
    return MessageHistoryFactory.get_session_history(session_id)



def ask(question, session_id='default'):

    retrieved_docs = []
    full_answer = ""

    for chunk in get_chain().stream(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    ):
        if "context" in chunk:
            retrieved_docs = chunk["context"]

        if "answer" in chunk and chunk["answer"]:
            answer_chunk = chunk["answer"]
            full_answer += answer_chunk
            yield {"type": "answer", "content": answer_chunk}


    cited = {int(n) for n in re.findall(r"\[(\d+)]", full_answer)}

    sources = []

    for doc in retrieved_docs:
        cid = doc.metadata.get("citation_id", "?")
        if isinstance(cid, int) and cid not in cited:
            continue
        sources.append({
            "citation_id": cid,
            "filename": doc.metadata.get("filename", "Unknown"),
            "page": doc.metadata.get("page_number", "Unknown")
        })

    if not sources:
        for doc in retrieved_docs:
            sources.append({
                "citation_id": doc.metadata.get("citation_id", "?"),
                "filename": doc.metadata.get("filename", "Unknown"),
                "page": doc.metadata.get("page_number", "Unknown")
            })

    yield { "type": "sources", "content": sources}



def clear_session(session_id: str) -> None:
    """Public API for the eval scripts, which currently do
    `rag_module.store.clear()` against a module-private dict."""
    MessageHistoryFactory.get_session_history(session_id).clear()


def ask_full(question, session_id='default'):
    """
    Use this when you don't need streaming.

    Returns:

    {
        "input": ...,
        "context": [...],
        "answer": "..."
    }
    """

    return get_chain().invoke(
        {"input": question},
        config={
            "configurable": {
                "session_id": session_id
            }
        }
    )
