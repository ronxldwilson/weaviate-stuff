"""
RAG Pipeline using:
- Weaviate Python Client v4
- SentenceTransformers for embeddings
- Cerebras LLM (llama3.3-70b)

Install:
pip install weaviate-client sentence-transformers cerebras python-dotenv
"""

import logging
import os
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from sentence_transformers import SentenceTransformer
from cerebras.cloud.sdk import Cerebras
from dotenv import load_dotenv

# =============================
# CONFIG
# =============================

load_dotenv()

WEAVIATE_URL = os.getenv('WEAVIATE_URL')
WEAVIATE_API_KEY = os.getenv('WEAVIATE_API_KEY')

CEREBRAS_API_KEY = os.getenv('CEREBRAS_API_KEY')
CEREBRAS_MODEL = os.getenv('CEREBRAS_MODEL')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# =============================
# CONNECT (Weaviate v4)
# =============================

client = weaviate.connect_to_weaviate_cloud(
    cluster_url=WEAVIATE_URL,
    auth_credentials=weaviate.auth.AuthApiKey(WEAVIATE_API_KEY)
)

try:
    logging.info("Connected to Weaviate.")

    # =============================
    # CREATE COLLECTION (Schema)
    # =============================

    collection_name = "DocumentChunk"

    # Delete if exists
    if client.collections.exists(collection_name):
        client.collections.delete(collection_name)
        logging.info(f"Deleted existing collection '{collection_name}'.")

    # Create collection with proper v4 syntax
    client.collections.create(
        name=collection_name,
        properties=[
            Property(name="text", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.none()  # BYO embeddings
    )
    logging.info(f"Created collection '{collection_name}'.")

    collection = client.collections.get(collection_name)
    logging.info(f"Collection '{collection_name}' is ready.")

    # =============================
    # INSERT DOCUMENTS
    # =============================

    documents = [
        "Refunds are allowed within 30 days if the item is unused.",
        "Shipping typically takes 3–5 business days.",
        "You can reach customer support via live chat or email.",
        "Warranty coverage lasts for one year from the date of purchase.",
        "Discount codes cannot be combined with other promotional offers.",
        "International orders may require additional customs fees.",
        "Items marked as 'final sale' are not eligible for returns.",
        "Order cancellations are allowed within the first 2 hours of purchase.",
        "Products come with a detailed setup guide inside the package.",
        "Gift cards are non-refundable and do not expire.",
        "Subscription plans renew automatically unless cancelled.",
        "Customer service is available 24/7 for urgent issues.",
        "Bulk orders qualify for special pricing; contact sales for details.",
        "We use SSL encryption to protect all payment transactions.",
        "Damaged items must be reported within 48 hours of delivery.",
    ]

    # Embedding model
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    doc_vectors = embedder.encode(documents)

    # Batch insert
    with collection.batch.dynamic() as batch:
        for text, vector in zip(documents, doc_vectors):
            batch.add_object(
                properties={"text": text},
                vector=vector
            )

    logging.info("Inserted documents into Weaviate.")

    # =============================
    # RETRIEVAL FUNCTION (v4)
    # =============================

    def retrieve(query, k=3):
        query_vector = embedder.encode([query])[0]

        result = collection.query.near_vector(
            near_vector=query_vector,
            limit=k,
            return_properties=["text"]
        )

        return [o.properties["text"] for o in result.objects]


    # =============================
    # CEREBRAS LLM
    # =============================

    cb = Cerebras(api_key=CEREBRAS_API_KEY)

    def generate_answer(query, chunks):
        context = "\n".join(chunks)

        prompt = f"""Use ONLY the context below to answer the question.
If the context does not contain the answer, say "I don't know."

Context:
{context}

Question: {query}
Answer:"""

        response = cb.chat.completions.create(
            model=CEREBRAS_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.2
        )

        return response.choices[0].message.content


    # =============================
    # FULL RAG PIPELINE
    # =============================

    query = input("Enter your query:")

    logging.info("Retrieving relevant chunks...")
    retrieved = retrieve(query)
    logging.info(f"Retrieved chunks: {retrieved}")

    logging.info("Generating answer...")
    answer = generate_answer(query, retrieved)

    print("\n" + "="*50)
    print("QUERY:", query)
    print("="*50)
    print("ANSWER:", answer)
    print("="*50)

finally:
    client.close()
    logging.info("Closed Weaviate connection.")