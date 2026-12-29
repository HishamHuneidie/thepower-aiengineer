"""
Tests for the RAG chunking done by provision: sizes, overlap, the last chunk and the real documents.
"""

from itertools import pairwise
from pathlib import Path

import pytest

from app.infrastructure.provision import load_document_chunk_pairs, split_into_chunks

DATA_DIR = Path(__file__).resolve().parents[1] / '.docker' / 'provision' / 'data'
SIZE, OVERLAP = 300, 30  # the values in .env


def rebuild(chunks: list[str], overlap: int) -> str:
    """Puts the chunks back together by dropping the repeated overlap of each one"""
    return chunks[0] + ''.join(chunk[overlap:] for chunk in chunks[1:])


# --- split_into_chunks


def test_short_text_is_one_chunk():
    assert split_into_chunks('hola', 10, 2) == ['hola']


def test_text_of_exactly_one_size_is_one_chunk():
    assert split_into_chunks('a' * 10, 10, 2) == ['a' * 10]


def test_one_char_more_makes_a_second_chunk_starting_overlap_before():
    text = '0123456789X'

    assert split_into_chunks(text, 10, 2) == ['0123456789', '89X']


def test_consecutive_chunks_share_the_overlap():
    chunks = split_into_chunks('abcdefghijklmnopqrstuvwxyz' * 3, 10, 3)

    for previous, current in pairwise(chunks):
        assert previous[-3:] == current[:3]


def test_no_chunk_is_longer_than_size():
    chunks = split_into_chunks('x' * 1000, 300, 30)

    assert max(len(c) for c in chunks) <= 300


def test_last_chunk_is_not_a_repeated_tail():
    # 570 chars: the chunk starting at 270 already ends at 570, so there must not be a third one at 540
    chunks = split_into_chunks('x' * 570, 300, 30)

    assert len(chunks) == 2


def test_nothing_is_lost_when_rebuilding():
    text = ''.join(chr(65 + i % 26) for i in range(1234))

    assert rebuild(split_into_chunks(text, 100, 15), 15) == text


def test_prefix_goes_in_front_of_every_chunk():
    chunks = split_into_chunks('x' * 25, 10, 2, prefix='Tema: carta\n')

    assert all(c.startswith('Tema: carta\n') for c in chunks)
    assert all(len(c) <= len('Tema: carta\n') + 10 for c in chunks)


def test_empty_text_has_no_chunks():
    assert split_into_chunks('', 10, 2) == []


def test_without_overlap_chunks_are_back_to_back():
    assert split_into_chunks('abcdef', 2, 0) == ['ab', 'cd', 'ef']


@pytest.mark.parametrize(('size', 'overlap'), [(10, 10), (10, 11), (0, 0), (10, -1)])
def test_invalid_size_or_overlap(size, overlap):
    # overlap >= size would never advance (or go backwards)
    with pytest.raises(ValueError):
        split_into_chunks('texto', size, overlap)


# --- load_document_chunk_pairs


def test_loads_txt_files_sorted_with_topic_and_prefix(tmp_path):
    (tmp_path / 'horarios.txt').write_text('Abrimos de martes a domingo.', encoding='utf-8')
    (tmp_path / 'grupos_y_eventos.txt').write_text('Menús para grupos.', encoding='utf-8')
    (tmp_path / 'notas.md').write_text('no es un txt', encoding='utf-8')

    pairs = load_document_chunk_pairs(tmp_path, SIZE, OVERLAP)

    assert [doc.path for doc, _ in pairs] == ['grupos_y_eventos.txt', 'horarios.txt']
    doc, chunks = pairs[0]
    assert doc.topic == 'grupos_y_eventos'
    assert doc.content == 'Menús para grupos.'
    assert chunks == ['Tema: grupos y eventos\nMenús para grupos.']


def test_empty_files_are_skipped(tmp_path):
    (tmp_path / 'vacio.txt').write_text('  \n', encoding='utf-8')
    (tmp_path / 'carta.txt').write_text('Paella 17,50 €', encoding='utf-8')

    pairs = load_document_chunk_pairs(tmp_path, SIZE, OVERLAP)

    assert [doc.path for doc, _ in pairs] == ['carta.txt']


# --- The real documents in .docker/provision/data


def real_pairs():
    return load_document_chunk_pairs(DATA_DIR, SIZE, OVERLAP)


def test_all_six_documents_are_loaded():
    assert [doc.topic for doc, _ in real_pairs()] == [
        'alergenos', 'carta', 'grupos_y_eventos', 'horarios', 'reservas', 'ubicacion_y_contacto',
    ]


def test_real_documents_are_chunked_without_losing_text():
    for doc, chunks in real_pairs():
        prefix = f'Tema: {doc.topic.replace("_", " ")}\n'
        assert all(c.startswith(prefix) for c in chunks), doc.path
        assert all(len(c) <= len(prefix) + SIZE for c in chunks), doc.path
        assert rebuild([c[len(prefix):] for c in chunks], OVERLAP) == doc.content, doc.path


def test_real_chunk_count():
    # 130 chunks in total: the number provision saved in Supabase
    assert sum(len(chunks) for _, chunks in real_pairs()) == 130
