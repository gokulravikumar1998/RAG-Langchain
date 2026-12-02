import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from pinecone.db_control.enums import vector_type
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()

if __name__ == '__main__':

    print("Injesting...")
    loader = UnstructuredLoader(
        file_path="/Users/gokul/Desktop/lanchain-course-tutorials/RAG-Langchain/src/rag_langchain/mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000,
    )
    docs = loader.load() # Load Documents from the file
    print("splitting...")
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
    ) # Split the documents into chunks
    chunks = text_splitter.split_documents(docs) # Split the documents into chunks
    print("length of chunks: ", len(chunks))
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY")) # Embed the chunks
    print("embedding...")
    PineconeVectorStore.from_documents(chunks,embeddings,index_name=os.getenv("INDEX_NAME")) # Store the chunks in the Pinecone index
    print("Injested successfully")
    # print("Creating index...")
    # pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    # index_name = os.getenv("INDEX_NAME")
    # if pc.has_index(index_name):
    #     print(f"Index {index_name} already exists")
    #     pc.delete_index(index_name)
    #     print(f"Index {index_name} deleted successfully")

    # pc.create_index(name=index_name, 
    #     dimension=1536,
    #     vector_type="dense",
    #     metric="cosine",
    # spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    # print(f"Index {index_name} created successfully")