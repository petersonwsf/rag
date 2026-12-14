# RAG — Perguntas e respostas com contexto recuperado

Implementação de um pipeline de **RAG** (*Retrieval-Augmented Generation*) em Python, feita sem frameworks de orquestração para entender cada etapa: gerar embeddings, recuperar os trechos mais parecidos com a pergunta e pedir a um LLM que responda usando somente esses trechos.

> Projeto de estudo, em desenvolvimento.

## Como funciona

```
documentos ──► embeddings ─┐
                           ├─► similaridade de cosseno ──► top_k trechos ──► LLM ──► resposta
pergunta   ──► embedding  ─┘
```

1. **Indexação:** os documentos são convertidos em vetores com o modelo multilíngue `intfloat/multilingual-e5-small` (Sentence Transformers) e mantidos em memória.
2. **Recuperação:** a pergunta é convertida em vetor e comparada com cada documento por similaridade de cosseno. Os `top_k` mais próximos são selecionados (padrão: 3).
3. **Geração:** os trechos recuperados são enviados como contexto ao LLM, instruído a responder em português e a dizer que não sabe quando o contexto não tem a resposta.

A base de conhecimento atual são seis textos curtos sobre Python (tipos de dados, funções, orientação a objetos, exceções, ambientes virtuais e programação assíncrona), definidos na lista `documents` em `main.py`.

## Tecnologias

- Python
- [Sentence Transformers](https://www.sbert.net/) para os embeddings
- NumPy para o cálculo de similaridade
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

Execute:

```bash
python main.py
```

Na primeira execução, o modelo de embeddings é baixado automaticamente.

## Configuração

| O que mudar | Onde, em `main.py` |
| --- | --- |
| Provedor do LLM (`"groq"` ou `"gemini"`) | constante `PROVIDER` |
| Pergunta | chamada `rag(...)` no fim do arquivo |
| Quantidade de trechos recuperados | parâmetro `top_k` |
| Base de conhecimento | lista `documents` |

A saída mostra a resposta do modelo seguida dos trechos recuperados, cada um com sua pontuação de similaridade.

## Próximos passos

- [ ] Carregar documentos a partir de arquivos
- [ ] Dividir textos longos em trechos (*chunking*)
- [ ] Guardar os embeddings em um banco vetorial
- [ ] Receber perguntas pelo terminal ou por uma API
- [ ] Fixar as versões das dependências e adicionar testes
