"""IVF search with an ID bitmap that selects eligible rows."""

import faiss
import numpy as np

from pabp.ivf import SearchResult


def faiss_bitmap(index: faiss.IndexIVFFlat, query: np.ndarray, selector: faiss.IDSelectorBitmap, k: int,
                 nprobe: int, lists: list[np.ndarray] | None = None) -> SearchResult:
    parameters = faiss.SearchParametersIVF(nprobe=nprobe, sel=selector)
    _, found = index.search(query[None], k, params=parameters)
    examined = 0
    if lists is not None:
        _, probed = index.quantizer.search(query[None], nprobe)
        examined = sum(len(lists[list_id]) for list_id in probed[0] if list_id >= 0)
    return SearchResult([int(vector_id) for vector_id in found[0] if vector_id >= 0], examined)


def bitmap_selector(labels: np.ndarray) -> tuple[np.ndarray, faiss.IDSelectorBitmap]:
    bitmap = np.packbits(labels, bitorder="little")
    return bitmap, faiss.IDSelectorBitmap(len(labels), faiss.swig_ptr(bitmap))
