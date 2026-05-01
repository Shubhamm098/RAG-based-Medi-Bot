from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()


# 1. Document Loading and Splitting
DATA_PATH = "data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf"
loader = PyPDFLoader(DATA_PATH)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = splitter.split_documents(docs)

# 2. Initialize the Embedding Model
# This object is what knows HOW to turn text into numbers
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 3. Initialize and Populate Vector Store in ONE step
# This replaces the faiss.IndexFlatL2, InMemoryDocstore, and .invoke() logic.
# It automatically handles the UUIDs and embedding generation internally.
vector_store = FAISS.from_documents(texts, embedding_model)

# 4. Save locally (Optional but recommended)
vector_store.save_local("faiss_index")

QUERY = "What are the symptoms of diabetes?"

retreiver = vector_store.as_retriever(search_kwargs={"k": 3})

similar_docs = retreiver.invoke(QUERY)

template = """
               
You are a medical assistant providing strictly concise information from the encyclopedia. 
Use the provided context to answer the query in exactly three lines.

Context: {context}
Query: {query}

Rules:
1. Every response must be exactly 3 lines/sentences.
2. If the answer is not in the context, say: 
   "Information not found in the encyclopedia. 
   Please consult a medical professional.
   No further data available."
3. Do not include introductory text like "Based on the context..."
 """


prompt = PromptTemplate(
   template=template,
   input_variables=["context", "query"]
)




llm = HuggingFaceEndpoint(
   repo_id="meta-llama/Llama-3.2-1B-Instruct",
   task="text2text-generation",
) 

parser = StrOutputParser()


model = ChatHuggingFace(llm=llm, temperature=0.7)

ques = input("what is the cause of disbetes")

chains = {"context": itemgetter("query") | retreiver, "query": RunnablePassthrough() } | prompt | model | parser


ans = chains.invoke({"query": ques})


print(ans)

















