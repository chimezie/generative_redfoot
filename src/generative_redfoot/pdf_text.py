'''
PDF text extraction via PyMuPDF, shared by every `PDF_*` block.

Opens the document from bytes, runs OCR page by page (collapsing whitespace so the text is compact enough for a
prompt), times it, and memoizes the result by SHA-256 of the bytes.

OCR (`get_textpage_ocr`) is performed by Tesseract, which must be installed on the system (macOS:
`brew install tesseract`; Debian/Ubuntu: `apt install tesseract-ocr`) or located via `TESSDATA_PREFIX`.
Text-layer extraction (`ocr=False`) needs only PyMuPDF.
'''
import hashlib
import io
import logging
import re
import time
from collections import OrderedDict

from generative_redfoot.limits import LimitExceededError

logger = logging.getLogger(__name__)


class MissingDependencyError(ImportError):
    '''An optional package is not installed; the message says how to install it (the CLI hides the traceback)'''


MAX_CACHED_DOCUMENTS = 32  # extracted texts kept in memory (least recently used are dropped)
MAX_CACHED_TEXT_BYTES = 1024 * 1024  # larger extractions are returned but not cached


class TextCache:
    '''Small in-memory LRU of extracted text; process-lifetime (no TTL). Callers run one at a time.'''

    def __init__(self, max_entries: int = MAX_CACHED_DOCUMENTS, max_text_bytes: int = MAX_CACHED_TEXT_BYTES):
        self.max_entries, self.max_text_bytes = max_entries, max_text_bytes
        self._items = OrderedDict()

    @staticmethod
    def key(file_bytes: bytes, ocr: bool) -> tuple[str, bool]:
        # The mode is part of the key: OCR and text-layer extraction of the same bytes differ
        return hashlib.sha256(file_bytes).hexdigest(), bool(ocr)

    def get(self, key) -> str | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)  # mark as recently used
        return self._items[key]

    def set(self, key, text: str) -> bool:
        '''Store text unless it is too large to be worth keeping; returns whether it was stored'''
        if self.max_entries <= 0 or len(text.encode('utf-8')) > self.max_text_bytes:
            return False
        self._items[key] = text
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return True

    def clear(self):
        self._items.clear()

    def __len__(self):
        return len(self._items)


_cache = TextCache()


def clear_cache():
    _cache.clear()


def _pymupdf():
    '''Import PyMuPDF, or explain how to install it'''
    try:
        import pymupdf  # noqa: PLC0415
    except ImportError:
        raise MissingDependencyError(
            "PDF reading requires the pymupdf package; install it with: pip install 'generative_redfoot[pdf]'"
        ) from None
    return pymupdf


def _check_page_count(pymupdf, file_bytes: bytes, max_pages: int) -> None:
    '''Raise LimitExceededError for a PDF with more than `max_pages` pages (unreadable PDFs are left to extraction)'''
    try:
        with pymupdf.open(stream=file_bytes, filetype='pdf') as doc:
            pages = doc.page_count
    except Exception:  # noqa: BLE001 (extraction reports an invalid PDF properly)
        return
    if pages > max_pages:
        raise LimitExceededError('the PDF has more pages than max_pdf_pages')


def normalize_ocr_text(text: str) -> str:
    '''Collapse whitespace runs (including newlines) to single spaces'''
    return re.sub(r'\s+', ' ', text)


def extract_pdf_text(
    file_bytes: bytes, ocr: bool, cache: TextCache | None = None, max_pages: int | None = None
) -> str:
    '''
    Extract text from PDF bytes: OCR'd (whitespace-normalized) when `ocr`, otherwise from the text layer as is.
    Results are memoized in `cache` (the module-level cache by default).

    Args:
        file_bytes: the PDF
        ocr: OCR each page instead of reading its text layer
        cache: where to memoize results
        max_pages: refuse longer PDFs (a service's `max_pdf_pages`), checked before the cache so a cached long PDF
            is refused too
    '''
    cache = _cache if cache is None else cache
    pymupdf = _pymupdf() if max_pages is not None else None
    if max_pages is not None:
        _check_page_count(pymupdf, file_bytes, max_pages)
    key = TextCache.key(file_bytes, ocr)
    if (cached := cache.get(key)) is not None:
        logger.debug('PDF text cache hit for %s (ocr=%s)', key[0][:12], ocr)
        return cached
    pymupdf = pymupdf or _pymupdf()

    out = io.StringIO()
    tail = ''  # last character written so far
    start = time.perf_counter()
    try:
        # The explicit filetype lets PyMuPDF open a bare byte stream (it has no filename to infer the format from)
        with pymupdf.open(stream=file_bytes, filetype='pdf') as doc:
            for page in doc:
                if ocr:
                    textpage = page.get_textpage_ocr()
                    page_text = normalize_ocr_text(page.get_text(textpage=textpage))
                else:
                    page_text = page.get_text()
                if tail and not tail.isspace() and not page_text[:1].isspace():
                    out.write('\n')  # never glue the last word of a page to the first word of the next
                out.write(page_text)
                tail = page_text[-1:] or tail
    except Exception as e:  # PyMuPDF's FileDataError is a RuntimeError too, so sort everything out in one place
        error_str = str(e).lower()
        corrupt = isinstance(e, getattr(pymupdf, 'FileDataError', ())) or 'no objects found' in error_str
        if corrupt or 'code=7' in error_str:
            raise ValueError('The provided PDF content is invalid or corrupted and cannot be processed') from e
        if isinstance(e, RuntimeError) and ('tessdata' in error_str or 'tesseract' in error_str):
            raise RuntimeError(
                'OCR needs Tesseract: install it (macOS: `brew install tesseract`; Debian/Ubuntu: '
                '`apt install tesseract-ocr`) or set TESSDATA_PREFIX; for PDFs that have a text layer, '
                'use PDF_filename_txt / PDF_raw_read_txt instead'
            ) from e
        raise
    text = out.getvalue()
    logger.info('Extracted PDF text (%s) in %.3fs', 'OCR' if ocr else 'text layer', time.perf_counter() - start)
    if not cache.set(key, text):
        logger.debug('Extracted text too large to cache for %s', key[0][:12])
    return text
