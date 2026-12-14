import os
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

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

model = SentenceTransformer('intfloat/multilingual-e5-small')

documents = [
    # Tipos de dados
    """As listas em Python são coleções ordenadas e mutáveis que podem guardar itens de tipos
    diferentes. Você adiciona elementos com append, remove com pop ou remove e acessa por índice.
    As tuplas são parecidas, mas imutáveis, o que as torna seguras para serem usadas como chaves
    de dicionário. Os conjuntos (sets) guardam elementos únicos e oferecem testes rápidos de
    pertencimento e operações como união e interseção.""",

    # Funções
    """As funções em Python são definidas com a palavra-chave def e aceitam argumentos
    posicionais, argumentos nomeados e valores padrão. A sintaxe args e kwargs permite que uma
    função receba qualquer quantidade de argumentos extras. Funções são objetos de primeira
    classe: podem ser passadas para outras funções, retornadas como valores e guardadas em
    variáveis.""",

    # Programação orientada a objetos
    """As classes em Python são definidas com a palavra-chave class e instanciadas ao serem
    chamadas. O método init inicializa os novos objetos, e self representa a instância atual.
    A herança permite que uma classe reaproveite e estenda o comportamento de uma classe pai,
    enquanto métodos especiais como str e eq personalizam o comportamento dos objetos com
    funções e operadores nativos.""",

    # Tratamento de erros
    """As exceções em Python são tratadas com os blocos try, except, else e finally. O código
    que pode falhar fica dentro do try, e o bloco except captura erros específicos, como
    ValueError ou FileNotFoundError. O bloco finally sempre é executado, o que o torna ideal
    para tarefas de limpeza, como fechar arquivos. Você também pode lançar suas próprias
    exceções com a palavra-chave raise.""",

    # Ambientes virtuais e pacotes
    """Ambientes virtuais mantêm as dependências de cada projeto Python isoladas dos demais.
    Você cria um com o módulo venv e o ativa antes de instalar pacotes com o pip. Um arquivo
    requirements lista as versões exatas dos pacotes que o projeto precisa, para que outras
    pessoas reproduzam o mesmo ambiente com um único comando.""",

    # Programação assíncrona
    """A biblioteca asyncio permite que o Python lide com várias operações de entrada e saída ao
    mesmo tempo, sem usar várias threads. Funções declaradas com async def são corrotinas, e a
    palavra-chave await as pausa até que um resultado esteja pronto. Essa abordagem é
    especialmente útil para requisições de rede, servidores web e qualquer programa que passe
    a maior parte do tempo esperando.""",
]

# Os modelos E5 esperam o prefixo "passage: " nos documentos e "query: " nas perguntas
doc_embeddings = model.encode([f"passage: {doc}" for doc in documents], normalize_embeddings=True)

def similaridade_cosseno(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def recuperar(query, top_k=3):
    query_embedding = model.encode(f"query: {query}", normalize_embeddings=True)

    similares = []
    for i, doc_embedding in enumerate(doc_embeddings):
          similaridade = similaridade_cosseno(query_embedding, doc_embedding)
          similares.append((i, similaridade))

    similares.sort(key=lambda x: x[1], reverse=True)

    return [(documents[idx], sim) for idx, sim in similares[:top_k]]



def gerar_resposta(query, documentos_recuperados):

      contexto = "\n".join([doc for doc, _ in documentos_recuperados])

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

     resposta = gerar_resposta(query, recuperados)

     return resposta, recuperados


resposta, docs = rag("Como funciona as classes em Python?")

print(resposta)

for doc, similaridade in docs:
     print(f"- {similaridade:.3f}: {doc}")