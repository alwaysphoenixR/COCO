from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
import os
from openai import OpenAI
load_dotenv()
client = OpenAI(
    api_key="AIzaSyCubhaaEzVgF8WvfGKFNfmsuUg2CDa5HqI",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)
model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=model_name)
vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",   # your local Qdrant Docker
    collection_name="minilm",
)
user_query=input("ASK SOMETHING ")
search_results=vector_db.similarity_search(query=user_query)
print(search_results)
## iterate on search result where each iteratble is result page conetnt is result.page_content page no file label file location write a loop for that this will give string .join for all 
# Assuming search_results is already obtained
context_list = []

for result in search_results:
    # Page content
    text = result.page_content

    # Metadata extraction
    metadata = result.metadata
    page_no = metadata.get("page", "unknown")            # internal page number
    page_label = metadata.get("page_label", page_no)    # visible page number if available
    file_path = metadata.get("source", "unknown")       # full file path
    total_pages = metadata.get("total_pages", "unknown")
    producer = metadata.get("producer", "")
    creator = metadata.get("creator", "")
    creation_date = metadata.get("creationdate", "")

    # Format nicely for context
    formatted_text = (
        f"[File: {file_path} | Page: {page_label}/{total_pages} | "
        f"Created by: {creator} | Producer: {producer} | Date: {creation_date}]\n"
        f"{text}"
    )
    
    context_list.append(formatted_text)

# Join everything into a single string
context_str = "\n\n".join(context_list)


# SYSTEM_PROMPT="""
# YOU ARE A HELPFUL AI ASSISTANT THAT ANSWERS USER QUERIES ON BASIS OF CONTEXT RETRIEVED FROM A PDF FILE ALONG WITH page_content and page_no 
# YOU SHOULD ONLY ANSWER THE USER ON THE BASIS OF CONTEXT ON THE FOLLOWING CONTEXT AND NAVIGATE THE USER AND NAVIGATE THE USER TO OPEN THE RIGHT PAGE TO KNOW MORE 
# CONTEXT:
# {context_str}
# """



# response = client.chat.completions.create(
#     model="gemini-2.5-flash",
#     messages=[
#         {"role": "system", "content": SYSTEM_PROMPT},
#         {
#             "role": "user",
#             "content": user_query
#         }
#     ]
# )
# print(response.choices[0].message.content)