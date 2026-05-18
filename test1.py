from langchain_huggingface import HuggingFaceEndpointEmbeddings

# Initialize with a model repo ID or dedicated endpoint URL
embeddings = HuggingFaceEndpointEmbeddings(
  #model="sentence-transformers/all-MiniLM-L6-v2", # or your endpoint_url
    model="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    huggingfacehub_api_token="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"
)

# 1. Embed a single query
query_vector = embeddings.embed_query("What is LangChain?")

# 2. Embed multiple documents
doc_vectors = embeddings.embed_documents([
    "LangChain is a framework for LLMs.",
    "Hugging Face provides model hosting."
])

print(f"Vector Dimension: {len(query_vector)}")
