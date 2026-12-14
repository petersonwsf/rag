"""Leitura de arquivos de texto e divisão em trechos (chunking)."""

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def read_text(raw):
    """Converte os bytes do arquivo em texto (UTF-8, com ou sem BOM)."""
    return raw.decode("utf-8-sig")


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
