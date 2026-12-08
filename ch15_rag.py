import tiktoken
from openai import OpenAI
from semchunk import chunkerify

client = OpenAI(api_key="your-api-key")
tokenizer = tiktoken.encoding_for_model("gpt-5")
chunker = chunkerify(tokenizer, chunk_size=300)

def get_embedding(text: str, model: str = "text-embedding-3-small"):
    """Generate embedding for text using OpenAI API."""
    response = client.embeddings.create(
        input=text,
        model=model
    )
    return response.data[0].embedding

async def process_document(content: str, filename: str, conn):
    """Chunk document, generate embeddings, and store in database."""

    # save document metadata
    doc_result = await conn.fetchrow(
        """
        INSERT INTO documents (content, filename)
        VALUES ($1, $2)
        RETURNING id
        """,
        content, filename
    )
    doc_id = doc_result['id']

    chunks = chunker(content) # chunk the document

    # generate embeddings and store chunks
    for idx, chunk_text in enumerate(chunks):
        embedding = get_embedding(chunk_text)

        await conn.execute(
            """
            INSERT INTO document_chunks
            (document_id, chunk_text, embedding, chunk_index)
            VALUES ($1, $2, $3, $4)
            """,
            doc_id, chunk_text, str(embedding), idx
        )

    return doc_id

async def search_documents(query: str, conn, top_k: int = 5):
    """Search for relevant document chunks using vector similarity."""

    # generate query embedding for our query
    query_embedding = get_embedding(query)

    # perform similarity search between our query embedding and other embeddings of the chunks
    results = await conn.fetch(
        """
        SELECT
            dc.chunk_text,
            d.filename,
            dc.embedding <=> $1::vector AS distance
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        ORDER BY dc.embedding <=> $1::vector
        LIMIT $2
        """,
        str(query_embedding), top_k
    )

    return [
        {
            "text": row['chunk_text'],
            "filename": row['filename'],
            "similarity": 1 - row['distance']  # convert distance to similarity
        }
        for row in results
    ]

async def answer_question(question: str, conn, max_context_tokens: int = 3000):
    """Generate answer using retrieved context."""

    # retrieve relevant chunks
    chunks = await search_documents(question, conn, top_k=10)

    # build context from chunks until we reach the token limit
    context_parts = []
    total_tokens = 0

    for chunk in chunks:
        chunk_tokens = len(tokenizer.encode(chunk['text']))
        if total_tokens + chunk_tokens > max_context_tokens:
            break
        context_parts.append(
            f"[From: {chunk['filename']}]\n{chunk['text']}\n"
        )
        total_tokens += chunk_tokens

    context = "\n".join(context_parts)

    # generate response with context
    response = client.chat.completions.create(
        model="gpt-5-chat-latest",
        messages=[
            {
                "role": "system",
                "content": """You are a helpful assistant. Answer questions
                based only on the provided context. If the context doesn't
                contain enough information, say so explicitly."""
            },
            {
                "role": "user",
                "content": f"""Context:\n{context}\n\nQuestion: {question}"""
            }
        ],
        temperature=0
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": [chunk['filename'] for chunk in chunks[:3]]
    }
