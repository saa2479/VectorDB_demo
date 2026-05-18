#from langchain_gigachat.chat_models import GigaChat
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from chromadb.config import Settings
from langchain_gigachat.embeddings.gigachat import GigaChatEmbeddings
#from langchain_chroma import Chroma
from langchain_qdrant import QdrantVectorStore
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing import List
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEndpointEmbeddings

TOKEN="..."

#llm = GigaChat(verify_ssl_certs=False, credentials=TOKEN)
#print("Available models:")
#for model in llm.get_models().data:
#    print(model.id_)

question = "Какой плащ носил Понтий Пилат"    

# Чистый LLM

#llm.model = "GigaChat" # Подешевле
#response = llm.invoke(question)
#print("Ответ просто LLM:")
#print(response.content)

# Без контекста

#class EmptyRetriever(BaseRetriever):
#    def _get_relevant_documents(self, query: str) -> List[Document]:
#        return []

#retriever = EmptyRetriever()

#qa_chain = RetrievalQA.from_chain_type(llm,
#    retriever=EmptyRetriever())                                    

#print("Ответ без контекста:")
#print(qa_chain.invoke({ "query": question})['result'])

# C контекстом

loader = PyPDFLoader("Master-i-Margarita.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)
documents = text_splitter.split_documents(documents)
print(f"Total documents: {len(documents)}")

embeddings = HuggingFaceEndpointEmbeddings(
  #model="sentence-transformers/all-MiniLM-L6-v2", # or your endpoint_url
  #  model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  #model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  #model="sergeyzh/LaBSE-ru-sts",
  # model="sergeyzh/rubert-mini-frida",
  model="sergeyzh/BERTA",
  # model="tomaarsen/mpnet-base-nli-matryoshka",
    huggingfacehub_api_token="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"
)

#embeddings = GigaChatEmbeddings(
#    credentials=TOKEN, verify_ssl_certs=False
#)

db = QdrantVectorStore.from_documents(
    documents,
    embeddings,
    url="http://localhost:6333",
    collection_name="sergeyzhBERTA500"
)

#db = QdrantVectorStore.from_existing_collection(
#    embedding=embeddings,
#    url="http://localhost:6333",
#    collection_name="minil6"
#)

q_vectors = embeddings.embed_query(question)
print(len(q_vectors))

#print(q_vectors)
#qa_chain2= RetrievalQA.from_chain_type(llm,
#    retriever=db.as_retriever())                                    

#print("Ответ c контекстом:")
#print(qa_chain2.invoke({ "query": question})['result'])
#docs = db.similarity_search(question, k=4)
docs = db.similarity_search_by_vector(q_vectors,k=4) 
print(len(docs))
#print(f"... {str(docs[0])[620:800]} ...")
print(docs[0])
print(docs[1])
print(docs[2])
print(docs[3])
