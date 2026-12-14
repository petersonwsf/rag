import os
import sys

from openai import OpenAI
from sentence_transformers import SentenceTransformer

from db import EMBEDDING_MODEL, search  # o db.py também carrega o .env

PROVIDER = "groq"  # "groq" ou "gemini"

if PROVIDER == "groq":
    llm = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    MODEL = "openai/gpt-oss-20b"
else:
    llm = OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    MODEL = "gemini-3.8-flash"

model = SentenceTransformer(EMBEDDING_MODEL)

def recuperar(query, top_k=3):
    # Os modelos E5 esperam o prefixo "query: " nas perguntas
    query_embedding = model.encode(f"query: {query}", normalize_embeddings=True)

    return search(query_embedding, top_k)


def gerar_resposta(query, documentos_recuperados):

      contexto = "\n\n".join([trecho for trecho, _, _ in documentos_recuperados])

      resposta = llm.chat.completions.create(
           model=MODEL,
           messages=[
                {
                     "role": "system",
                     "content": "Answer using only the context provided. "
                                "If the context does not contain the answer, say you don't know. "
                                "Respond in Portuguese"
                },
                {"role": "user", "content": f"Context:\n{contexto}\n\nQuestion: {query}"},
           ],
           temperature=1
      )

      return resposta.choices[0].message.content

def rag(query, top_k=3):
     recuperados = recuperar(query, top_k)

     if not recuperados:
          sys.exit("Nenhum trecho no banco. Indexe um arquivo com: python ingest.py <arquivo>")

     resposta = gerar_resposta(query, recuperados)

     return resposta, recuperados


resposta, trechos = rag("Como funciona as classes em Python?")

print(resposta)

for trecho, arquivo, similaridade in trechos:
     print(f"- {similaridade:.3f} [{arquivo}]: {trecho}")
