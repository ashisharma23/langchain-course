import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from pinecone import Pinecone

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")

    loader = UnstructuredLoader(
        file_path="mediumblog1.txt", chunking_strategy="basic", max_characters=1000000
    )
    document = loader.load()
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"Created {len(texts)} chunks")

    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("INDEX_NAME"))

    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.getenv("INDEX_NAME")
    )

    if pc.has_index(os.getenv("INDEX_NAME")):
        print(f"Index '{os.getenv("INDEX_NAME")}' created successfully")
        index.describe_index_stats()
        print(
            f"Index '{os.getenv("INDEX_NAME")}' stats: {index.describe_index_stats()}"
        )
    else:
        print(f"Index '{os.getenv("INDEX_NAME")}' not found")

    print("Ingestion completed successfully")
