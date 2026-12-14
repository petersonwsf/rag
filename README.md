# RAG — Perguntas e respostas com contexto recuperado

Implementação de um pipeline de **RAG** (*Retrieval-Augmented Generation*) em Python, feita sem frameworks de orquestração para entender cada etapa: gerar embeddings, recuperar os trechos mais parecidos com a pergunta e pedir a um LLM que responda usando somente esses trechos.

> Projeto de estudo, em desenvolvimento.

## Como funciona

```
ingestão:  arquivo ──► texto ──► trechos ──► embeddings ──► PostgreSQL (pgvector)
consulta:  pergunta ──► embedding ──► busca por cosseno ──► top_k trechos ──► LLM ──► resposta
```

1. **Ingestão:** o arquivo (`.txt`, `.md` ou `.pdf`) é dividido em trechos, convertidos em vetores com o modelo multilíngue `intfloat/multilingual-e5-small` (Sentence Transformers) e gravados no banco.
2. **Recuperação:** a pergunta é convertida em vetor e o banco devolve os `top_k` trechos mais próximos por distância de cosseno (padrão: 3).
3. **Geração:** os trechos recuperados são enviados como contexto ao LLM, instruído a responder em português e a dizer que não sabe quando o contexto não tem a resposta.

O arquivo `docs/python_basico.txt` traz seis textos curtos sobre Python para testar.

## Tecnologias

- Python
- [Sentence Transformers](https://www.sbert.net/) para os embeddings
- PostgreSQL com [pgvector](https://github.com/pgvector/pgvector) como banco vetorial
- [pypdf](https://pypdf.readthedocs.io/) para a leitura de PDF
- SDK da OpenAI, apontando para a API do [Groq](https://groq.com/) ou do [Gemini](https://ai.google.dev/)
- python-dotenv para as variáveis de ambiente

## Como executar

Crie e ative um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
.venv\Scripts\activate         # Windows
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz com a chave do provedor que for usar:

```env
GROQ_API_KEY=sua_chave
GEMINI_API_KEY=sua_chave
```

Suba o banco, indexe um arquivo e faça a pergunta:

```bash
docker compose up -d
python ingest.py docs/python_basico.txt
python main.py
```

O programa mostra `Pergunta:` e espera você digitar.

Na primeira execução, o modelo de embeddings é baixado automaticamente.

## Banco vetorial e ingestão de arquivos

A ingestão é manual: um comando por arquivo, nos formatos `.txt`, `.md` (em UTF-8) e `.pdf`. PDFs escaneados, só com imagens, não são lidos.

Suba o PostgreSQL com pgvector (as tabelas são criadas por `db/init.sql`):

```bash
docker compose up -d
```

Indexe um arquivo:

```bash
python ingest.py caminho/do/arquivo.txt
```

O texto é dividido em trechos de 350 tokens, com 50 de sobreposição, e cada trecho é gravado com o seu embedding. Um arquivo com o mesmo conteúdo não é indexado duas vezes. Se o arquivo for editado, a nova versão é indexada e a anterior continua no banco.

A conexão usa os mesmos padrões do `docker-compose.yml`; para mudar, defina `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`, `POSTGRES_DB` ou `DATABASE_URL` no `.env`.

## Configuração

| O que mudar | Onde, em `main.py` |
| --- | --- |
| Provedor do LLM (`"groq"` ou `"gemini"`) | constante `PROVIDER` |
| Pergunta | informada no terminal, sem alterar o código |
| Quantidade de trechos recuperados | parâmetro `top_k` |
| Base de conhecimento | arquivos indexados com `ingest.py` |

A saída mostra a resposta do modelo.

## Próximos passos

- [x] Carregar documentos a partir de arquivos `.txt` e `.md`
- [x] Dividir textos longos em trechos (*chunking*)
- [x] Guardar os embeddings em um banco vetorial
- [x] Consultar o banco
- [x] Ler arquivos PDF
- [x] Receber perguntas pelo terminal
- [ ] Receber perguntas por uma API
- [ ] Fixar as versões das dependências e adicionar testes
