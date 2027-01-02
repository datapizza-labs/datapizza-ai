from datapizza.modules.splitters.recursive_splitter import RecursiveSplitter
from datapizza.type.type import Node


def test_recursive_splitter():
    recursive_splitter = RecursiveSplitter(max_char=10, overlap=0)
    chunks = recursive_splitter.split(Node(content="This is a test string"))
    assert len(chunks) == 1


def _tree(*texts):
    return Node(children=[Node(content=text) for text in texts])


def test_recursive_splitter_counts_separators_in_max_char():
    splitter = RecursiveSplitter(max_char=10, overlap=0)
    chunks = splitter.split(_tree("aaa", "bbb", "ccc", "ddd"))
    assert [chunk.text for chunk in chunks] == ["aaa bbb", "ccc ddd"]
    assert all(len(chunk.text) <= 10 for chunk in chunks)


def test_recursive_splitter_overlap_respects_max_char():
    splitter = RecursiveSplitter(max_char=10, overlap=4)
    chunks = splitter.split(_tree("aaa", "bbb", "ccc", "ddd"))
    assert [chunk.text for chunk in chunks] == ["aaa bbb", "bbb ccc", "ccc ddd"]


def test_recursive_splitter_no_chunk_made_only_of_overlap():
    splitter = RecursiveSplitter(max_char=10, overlap=5)
    chunks = splitter.split(_tree("aaaa", "bbbb", "cccccccccccc"))
    assert [chunk.text for chunk in chunks] == ["aaaa bbbb", "cccccccccccc"]
