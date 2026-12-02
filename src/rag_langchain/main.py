import os
from dotenv import load_dotenv
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore

load_dotenv("/Users/gokul/Desktop/lanchain-course-tutorials/RAG-Langchain/.env")

print("initilizing Components...")
embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
llm = ChatOpenAI(model="gpt-5",temperature=0.0)
vectorstore = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"),embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based on the following context:
{context}

Question: {question}
Provide a detailed answer :"""
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def retrivel_chain_without_lcel(query:str):
    docs = retriever.invoke(query)
    context = format_docs(docs)
    prompt = prompt_template.format(context=context,question=query)
    messages = [HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    return response.content


def create_retrieval_chain_with_lcel():
    """
    create a retrieval chain using LCEL (Langchain Expression Language)
    Returns the chain which can be invoked with {"question": "..."}

    """
    retrieval_chain = (
    RunnablePassthrough.assign(
        context=itemgetter("question") | retriever | format_docs
    )
    | prompt_template
    | llm
    | StrOutputParser())
    return retrieval_chain
if __name__ == "__main__":
    print("retrivieving documents...")
    question = "What is Pinecone in machine learning?"
    response = retrivel_chain_without_lcel(question)
   # print(response)

    print("retrieving documents with LCEL...")
    retrieval_chain = create_retrieval_chain_with_lcel()
    response = retrieval_chain.invoke({"question": question})
    print("-"*100)
    print(f"Response: {response}")
    print("-"*100)

