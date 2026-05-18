from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_gigachat.chat_models import GigaChat
from langchain_gigachat.embeddings.gigachat import GigaChatEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.retrievers import BaseRetriever,Document
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
import os

os.system('cls' if os.name == 'nt' else 'clear')

#Токен для LLM
TOKEN="MDE5ZGZjZDItMDdmOS03NWExLThlY2QtODQ4NGM1MDQ1MGY5OmVkZTc2YWQ2LTZkMWItNDY5OC1iNjgxLWFjNmJlZWIwNTBjMg=="
#question = "Как получить JWT токен для VectorDB ?"
question = "Какой плащ носил Понтий Пилат?"
chunk_size = 700
chunk_overlap = 200
collection_name = "Demo_giga_700"
load_to_db = False
test_llm = False
test_context_llm = True

def print_with_wrap(text, width=1000):
    """Выводит текст с переносом каждые width символов"""
    for i in range(0, len(text), width):
        print(text[i:i+width])

#Подключение к векторной БД
client = QdrantClient(host="localhost", port=6333)

#Очистим экран
import os
os.system('cls' if os.name == 'nt' else 'clear')

print("###################")
print("Подключаем GigaChat")
print("###################")

llm = GigaChat(verify_ssl_certs=False, credentials=TOKEN)
print("-----------------")
print("Доступные модели:")
print("-----------------")
for model in llm.get_models().data:
    print(model.id_)


os.system('cls' if os.name == 'nt' else 'clear')


print("#########################")
print("Зададим вопрос GigaChat'у")
print("#########################")
print("????????????????????????????????")
print(f"\"{question}\"")
print("????????????????????????????????")

# Чистый LLM
if test_llm:
  llm.model = "GigaChat" # Источник мудрости- большая языковая модель
  response = llm.invoke(question) #Передаем наш вопрос

  print("-----------------")
  print("Ответ чистой LLM:")
  print("-----------------")
  print(response.content)
  
os.system('cls' if os.name == 'nt' else 'clear')

print("##################")
print("Поиск с контекстом")
print("##################")


# C контекстом

print("#####################################################################################################################")
print(f"Готовим контекст.Загружаем свои документы , разбив на фрагменты по {chunk_size} символов с перекрытием {chunk_overlap} ")
print("#####################################################################################################################")


loader = PyPDFLoader("Demo.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
)

documents = text_splitter.split_documents(documents)
print("--------------------------------------------------------------")
print(f"Мы получили {len(documents)} фрагментов из исходного документа")
print("--------------------------------------------------------------")


print("################################################################")
print(f"Переведем фрагменты в вектора (embeddings) и загрузим в VectorDB")
print("################################################################")


embeddings = GigaChatEmbeddings(
  credentials=TOKEN, verify_ssl_certs=False
)

if load_to_db:

  #Очистим БД удалив коллецию
  client.delete_collection(collection_name=collection_name)

  db = QdrantVectorStore.from_documents(
    documents,
    embeddings,
    url="http://localhost:6333",
    collection_name=collection_name
  )

#Проверка загрузки векторов
try:
    # Получение информации о коллекции
    collection_info = client.get_collection(collection_name)
    points_count=client.count(collection_name=collection_name, exact=True)

    # Вывод количества векторов (и точек) в консоль
    print("---------------------------------------------------------------------------------") 
    print(f"Количество векторов звгруженных в VectorDB (vectors_count): {points_count.count}")
    print("---------------------------------------------------------------------------------")

except Exception as e:
    print(f"Ошибка: {e}. Убедитесь, что коллекция '{collection_name}' существует.")

os.system('cls' if os.name == 'nt' else 'clear')
print("##################################################################")
print("Повторим вопрос Gigachat'у используя VectorDB для поиска контекста")
print("##################################################################")
print("???????????????????????????????")
print(f"\"{question}\"")
print("???????????????????????????????")


if not load_to_db:
  db = QdrantVectorStore.from_existing_collection(
     embedding=embeddings,
     url="http://localhost:6333",
     collection_name=collection_name
  )

print("-------------------")
print("Ответ c контекстом:")
print("-------------------")

#Обращаемся к ЛЛМ с использованием векторной БД"
if test_context_llm: 
  qa_chain2= RetrievalQA.from_chain_type(llm,
     retriever=db.as_retriever())                                    
  print(qa_chain2.invoke({ "query": question})['result']) 
  
os.system('cls' if os.name == 'nt' else 'clear')
print("#############################################################################")
print("МАГИЯ!")
print("Посмотрим что получил GigaChat в качестве контекста.Выполним векторный поиск.")
print("similarity_search_by_vector(q_vectors,k=4)")
print("#############################################################################")

docs = db.similarity_search(question,k=4) 

print("-------------------")
print("Что нашла VectorDB:")
print("-------------------")
print("#############################################################################")
print(docs[0])
print("#############################################################################")
print(docs[1])
print("#############################################################################")
print(docs[2])
print("#############################################################################")
print(docs[3])
print("#############################################################################")


print("СПАСИБО ЗА ВНИМАНИЕ!")

