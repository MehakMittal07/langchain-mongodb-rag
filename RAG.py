import os
from pymongo import MongoClient
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv



load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MONGO_URI = os.getenv("MONGO_URI")



client = MongoClient(MONGO_URI)

dbName = "pdf_project_db"
collectionName = "document_vectors"
index_name = "vector_index"

collection = client[dbName][collectionName]

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY,
    output_dimensionality=768 
)

vectorStore = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embeddings,
    index_name=index_name
)

# ==========================================
# 3. SET UP THE RAG PIPELINE (USING LCEL)
# ==========================================
# Setup retriever to pull top 4 chunks
retriever = vectorStore.as_retriever(search_kwargs={"k": 4})

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GEMINI_API_KEY,
    temperature=0.2
)

# Define prompt template
system_prompt = (
    "You are a helpful assistant answering questions based on a provided document.\n"
    "Use the following pieces of retrieved context to answer the user's question.\n"
    "If you don't know the answer, say that you don't know.\n\n"
    "Context:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# Helper function to format retrieved documents into a single text block
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Build the LCEL Chain using the pipe (|) operator
# This completely replaces create_retrieval_chain
rag_chain = (
    {
        "context": lambda x: format_docs(retriever.invoke(x["input"])),
        "input": lambda x: x["input"]
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ==========================================
# 4. EXECUTE THE SEARCH
# ==========================================
if __name__ == "__main__":
    print("\n--- LCEL RAG System Ready ---")
    
    user_query = "What is the main topic of the MongoDB tutorial?"
    
    print(f"\n🗣️ You asked: '{user_query}'")
    print("🔍 Searching MongoDB Atlas and generating answer...")
    
    try:
        # Run the LCEL chain
        answer = rag_chain.invoke({"input": user_query})
        
        print("\n🤖 Gemini's Answer:")
        print(answer)
            
    except Exception as e:
        print(f"\n❌ Error during retrieval: {e}")