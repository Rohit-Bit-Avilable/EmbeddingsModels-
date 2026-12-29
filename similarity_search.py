from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
load_dotenv()

embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

doccuments = [
    "Kathmandu is the capital of Nepal.",
    "Python is a programming language.",
    "Mount Everest is the highest mountain in the world.",

]

query = "What mt everest ? "

docs_embeddings = embeddings.embed_documents(doccuments)
query_embeddings = embeddings.embed_query(query)

score = cosine_similarity(docs_embeddings,[query_embeddings]) # similarity of query and doccuments 
print(score)
index,score = sorted(list(enumerate(score)),key=lambda x:x[1])[-1]   # sort the query according to accending order 
print(query)
print(doccuments[index])
print("similarity score is ",score)



# embedding mode are used for scementic search 