"""Leitura de arquivos (texto e PDF) e divisão em trechos (chunking)."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def read_text(raw, extension):
    """Converte os bytes do arquivo em texto, conforme a extensão."""
    if extension == ".pdf":
        return read_pdf(raw)
    return raw.decode("utf-8-sig")  # UTF-8, com ou sem BOM


def read_pdf(raw):
    """Extrai o texto de um PDF. PDFs escaneados (só imagem) não têm texto para extrair."""
    try:
        pages = [page.extract_text() for page in PdfReader(BytesIO(raw)).pages]
    except PyPdfError as error:
        raise ValueError(f"não foi possível ler o PDF ({error})") from error

    # O PostgreSQL não aceita o caractere nulo, que aparece em alguns PDFs
    return "\n\n".join(pages).replace("\x00", "")


def chunk(text, tokenizer, size=350, overlap=50):
    """Divide o texto em janelas de `size` tokens, repetindo `overlap` tokens entre elas.

    Os trechos são recortados do texto original, então acentos e formatação são preservados.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap deve ser maior ou igual a 0 e menor que size")

    # Posição (início, fim) de cada token dentro do texto original
    offsets = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False,  # o texto inteiro passar do limite do modelo é esperado aqui
    )["offset_mapping"]

    for start in range(0, len(offsets), size - overlap):
        window = offsets[start:start + size]
        yield text[window[0][0]:window[-1][1]]
        if start + size >= len(offsets):
            break
