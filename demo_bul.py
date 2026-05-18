from langchain_gigachat.chat_models import GigaChat
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_gigachat.embeddings.gigachat import GigaChatEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing import List
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from qdrant_client import QdrantClient




#Токен для LLM
TOKEN="MDE5ZGZjZDItMDdmOS03NWExLThlY2QtODQ4NGM1MDQ1MGY5OmVkZTc2YWQ2LTZkMWItNDY5OC1iNjgxLWFjNmJlZWIwNTBjMg=="

bulgakov = False #
question = "Как получить JWT токен для VectorDB ?"
if bulgakov:
  question = "Какой плащ был у Понтия Пилата ?"
chunk_size = 700
chunk_overlap = 200
collection_name = "Demo1"

load_to_db = False
test_llm = False
test_context_llm = True
giga_embed = False

def print_with_wrap(text, width=1000):
    """Выводит текст с переносом каждые width символов"""
    for i in range(0, len(text), width):
        print(text[i:i+width])

#Подключение к векторной БД
client = QdrantClient(host="localhost", port=6333)

#Очистим экран
import os
os.system('cls' if os.name == 'nt' else 'clear')

input("Нажмите Enter чтобы начать...")

print("###################")
print("Подключаем GigaChat")
print("###################")

llm = GigaChat(verify_ssl_certs=False, credentials=TOKEN)
print("-----------------")
print("Доступные модели:")
print("-----------------")
for model in llm.get_models().data:
    print(model.id_)
input("Нажмите Enter чтобы продолжить...")

os.system('cls' if os.name == 'nt' else 'clear')


print("#########################")
print("Зададим вопрос GigaChat'у")
print("#########################")
print("????????????????????????????????")
print(f"\"{question}\"")
print("????????????????????????????????")
input("Нажмите Enter чтобы продолжить...")


# Чистый LLM
if test_llm:
  llm.model = "GigaChat" # Подешевле
  response = llm.invoke(question)
  print("-----------------")
  print("Ответ чистой LLM:")
  print("-----------------")
  print(response.content)
  input("Нажмите Enter чтобы продолжить...")

if not test_llm:
  if bulgakov:
    print_with_wrap("Понтий Пилат — римский прокуратор Иудеи во времена Иисуса Христа (около 26–36 годов н.э.). В Библии упоминается, что Пилат был одет в обычное римское одеяние во время суда над Иисусом Христом.Само описание одежды Пилата редко встречается в исторических источниках и библейских текстах, однако принято считать, что это был обычный римский военный плащ — **тога**, часто дополненный специальным одеянием, известным как **«туника претекста»** (tunica praetexta), которое носили высшие должностные лица Римской империи. Это длинная шерстяная одежда белого цвета с пурпурной каймой вдоль плеч и по краю рукавов.Также Пилату могли принадлежать официальные знаки власти: лавровый венок императора и золотой перстень с печатью. Однако никаких конкретных деталей относительно внешнего вида плаща именно Понтия Пилата не сохранилось ни в историческом контексте, ни в искусстве Средних веков и Возрождения, где зачастую изображали его в пышной парадной одежде, соответствующей представлениям художников о величии римского магистрата.Таким образом, нельзя точно сказать, какой конкретно плащ носил Понтий Пилат, но чаще всего в художественной литературе и кино его изображают в официальной парадной одежде древних римлян, такой как пурпурная тога или та же туника претекста.")
  input("Нажмите Enter чтобы продолжить...")

# Без контекста

#class EmptyRetriever(BaseRetriever):
#    def _get_relevant_documents(self, query: str) -> List[Document]:
#        return []

#retriever = EmptyRetriever()

#qa_chain = RetrievalQA.from_chain_type(llm,
#    retriever=EmptyRetriever())                                    

#print("Ответ без контекста:")
#print(qa_chain.invoke({ "query": question})['result'])

print("##################")
print("Поиск с контекстом")
print("##################")
input("Нажмите Enter чтобы продолжить...")

# C контекстом

print("#####################################################################################################################")
print(f"Готовим контекст.Загружаем свои документы разбив на фрагменты по {chunk_size} символов с перекрытием {chunk_overlap} ")
print("#####################################################################################################################")
input("Нажмите Enter чтобы продолжить...")

loader = PyPDFLoader("Demo.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    add_start_index=True,
)

documents = text_splitter.split_documents(documents)
print("--------------------------------------------------------------")
print(f"Мы получили {len(documents)} фрагментов из исходного документа")
print("--------------------------------------------------------------")
input("Нажмите Enter чтобы продолжить...")

print("################################################################")
print(f"Переведем фрагменты в вектора (embeddings) и загрузим в VectorDB")
print("################################################################")
input("Нажмите Enter чтобы продолжить...")


if giga_embed:
  embeddings = GigaChatEmbeddings(
      credentials=TOKEN, verify_ssl_certs=False
  )
else:
  embeddings = HuggingFaceEndpointEmbeddings(
    model="sergeyzh/BERTA",
    huggingfacehub_api_token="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"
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


print("##################################################################")
print("Повторим вопрос Gigachat'у используя VectorDB для поиска контекста")
print("##################################################################")
print("???????????????????????????????")
print(f"\"{question}\"")
print("???????????????????????????????")
input("Нажмите Enter чтобы продолжить...")

if not load_to_db:
  db = QdrantVectorStore.from_existing_collection(
     embedding=embeddings,
     url="http://localhost:6333",
     collection_name=collection_name
  )

q_vectors = embeddings.embed_query(question)
#print(len(q_vectors))

print("-------------------")
print("Ответ c контекстом:")
print("-------------------")


#print(q_vectors)

#Обращаемся к ЛЛМ с использованием векторной БД"
if test_context_llm: 
  qa_chain2= RetrievalQA.from_chain_type(llm,
     retriever=db.as_retriever())                                    
  print(qa_chain2.invoke({ "query": question})['result']) 
  
if not test_context_llm: 
   if bulgakov:
     print("Понтий Пилат носил \"белый плащ с кровавым (или багряным) подбоем\".")


input("Нажмите Enter чтобы продолжить...")

print("#############################################################################")
print("МАГИЯ!")
print("Посмотрим что получил GigaChat в качестве контекста.Выполним векторный поиск.")
print("similarity_search_by_vector(q_vectors,k=4)")
print("#############################################################################")
#print(qa_chain2.invoke({ "query": question})['result'])
docs = db.similarity_search(question, k=4)
#docs = db.similarity_search_by_vector(q_vectors,k=4) 

print("-------------------")
print("Что нашла VectorDB:")
print("-------------------")
print(docs[0])
print(docs[1])
print(docs[2])
print(docs[3])

#print(len(docs))
input("Нажмите Enter чтобы продолжить...")
print("СПАСИБО ЗА ВНИМАНИЕ!")
input("Нажмите Enter чтобы продолжить...")
#print(f"... {str(docs[0])[620:800]} ...")
#print(docs[0])
#print(docs[1])
#print(docs[2])
#print(docs[3])
