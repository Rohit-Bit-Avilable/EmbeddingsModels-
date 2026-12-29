from langchain_huggingface import HuggingFaceEmbeddings


from dotenv import load_dotenv

embeddings = HuggingFaceEmbeddings(
    model = "sentence-transformers/all-MiniLM-L6-v2",

)
text = 'who is the first pm of nepal ?'

vector = embeddings.embed_query(text)

print(str(vector))