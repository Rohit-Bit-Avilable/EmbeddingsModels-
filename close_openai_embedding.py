from langchain_openai import OpenAIEmbeddings

from dotenv import load_dotenv 

embedding = OpenAIEmbeddings(
    model = "xyz",
    dimensions=32
)
# multiple Query
doccuments = [
    "What is the capital of nepal?",
    "Who is the first pm of Nepal?",
    "What is the largest lake in Nepal?"
]

result = embedding.embed_documents(doccuments)  
print(str(result))