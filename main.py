import os
from pymongo import MongoClient
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from dotenv import load_dotenv


load_dotenv()


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MONGO_URI = os.getenv("MONGO_URI")



client = MongoClient(MONGO_URI)

# Use dynamic absolute paths to prevent "File not found" errors
current_dir = os.path.dirname(os.path.abspath(__file__))
pdf_path = os.path.join(current_dir, "mongodb_tutorial.pdf")

# ==========================================
# 2. DOCUMENT LOADING & PREPROCESSING
# ==========================================
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"Could not find the PDF file at: {pdf_path}")

print("Loading PDF document...")
loader = PyPDFLoader(pdf_path)
pages = loader.load()

# Filter out pages that are mostly blank or low-text (less than 20 words)
cleaned_pages = []
for page in pages:
    if len(page.page_content.split(" ")) > 20:
        cleaned_pages.append(page)

print(f"Original pages: {len(pages)} | Keepable pages: {len(cleaned_pages)}")

# ==========================================
# 3. METADATA TAGGING (GEMINI STRUCTURAL LLM)
# ==========================================
# Define the schema using Pydantic (Gemini's required format)
class DocumentMetadata(BaseModel):
    title: str = Field(description="The title or main topic of the document page")
    keywords: list[str] = Field(description="A list of key terms found in the text")
    hasCode: bool = Field(description="True if the text contains code snippets, False otherwise")

# Setup Gemini with structured output configuration
llm = ChatGoogleGenerativeAI(
    google_api_key=GEMINI_API_KEY, 
    temperature=0, 
    model="gemini-1.5-flash"
)
structured_llm = llm.with_structured_output(DocumentMetadata)

print("Extracting rich metadata for pages using Gemini...")
docs = []
for page in cleaned_pages:
    try:
        # Ask Gemini to extract structural details based on the Pydantic schema
        extracted = structured_llm.invoke(page.page_content)
        
        # Inject the extracted parameters directly into the page's metadata
        page.metadata["title"] = extracted.title
        page.metadata["keywords"] = extracted.keywords
        page.metadata["hasCode"] = extracted.hasCode
        docs.append(page)
    except Exception as e:
        print(f"Skipping page extraction due to an error: {e}")
        docs.append(page) # Save the text fallback even if AI mapping fails

# ==========================================
# 4. TEXT SPLITTING (CHUNKING)
# ==========================================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=150
)

split_docs = text_splitter.split_documents(docs)
print(f"✅ Successfully created {len(split_docs)} text chunks with Gemini metadata!")

# ==========================================
# 5. VECTOR EMBEDDINGS & ATLAS INGESTION
# ==========================================
print("\n--- Starting Vector Search Ingestion ---")

# Initialize Gemini Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
   model="gemini-embedding-001",
    google_api_key=GEMINI_API_KEY,
    output_dimensionality=768
)

# Connect to target database database and collection
db = client["pdf_project_db"] 
collection = db["document_vectors"]

try:
    print("Generating vector embeddings and inserting documents into MongoDB Atlas...")
    vectorStore = MongoDBAtlasVectorSearch.from_documents(
        documents=split_docs, 
        embedding=embeddings, 
        collection=collection 
    )
    print("✅ Success! Your pipeline ran flawlessly and saved all chunks to MongoDB Atlas.")
    
except Exception as e:
    print(f"❌ Failed to push vector objects to MongoDB: {e}")