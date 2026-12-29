"""Build the FAISS index of the AuroraStay assistant: PDFs -> sections -> chunks -> vectors.

Usage: python build_index.py <folder with the four policy PDFs> <output folder>
"""
import json
import re
import sys
from pathlib import Path

from docling.document_converter import DocumentConverter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

# File name -> (document title, policy code)
DOC_INFO = {
    "aurorastay_booking_terms_and_cancellation_policy.pdf": [
        "Booking Terms and Cancellation Policy",
        "AS-01"
    ],
    "aurorastay_room_and_property_information.pdf": [
        "Room and Property Information Guide",
        "AS-02"
    ],
    "aurorastay_refunds_and_additional_charges_guide.pdf": [
        "Refunds and Additional Charges Guide",
        "AS-03"
    ],
    "aurorastay_guest_conduct_accessibility_and_resolution_guidelines.pdf": [
        "Guest Conduct, Accessibility, Safety, and Resolution Guidelines",
        "AS-04"
    ]
}
MATRIX_HOME = "AS-02"          # the property matrix is indexed from this document only
BOILERPLATE = ['Document map', 'How to use this policy']
CHUNK_SIZE, CHUNK_OVERLAP = 400, 50

# Same embedding model, version and input limit as the API
CONFIG = json.loads((Path(__file__).parent.parent / "backend" / "rag_config.json").read_text())
tokenizer = AutoTokenizer.from_pretrained(CONFIG["embed_model"], revision=CONFIG["embed_revision"])


def compact_tables(markdown: str) -> str:
    """Remove the padding Docling adds to table cells; it carries no meaning and uses up tokens."""
    lines = []
    for line in markdown.split("\n"):
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            # The |---|---| line under a header is shortened; every other row keeps its text
            is_rule_line = all(re.fullmatch(r":?-+:?", cell) for cell in cells)
            line = "|" + "---|" * len(cells) if is_rule_line else "| " + " | ".join(cells) + " |"
        lines.append(line)
    return "\n".join(lines).strip()


def make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Token-aware splitter: paragraphs first, then lines (table rows), then sentences."""
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,                             # count tokens the way the embedding model does
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "##", ". ", " ", ""],   # tried in this order
    )


def is_cover_page(heading: str, body: str) -> bool:
    """True for the text of the cover page, which is repeated in every document and holds no rules."""
    return heading in BOILERPLATE or "Policy code" in body[:200]


def property_matrix(docs: dict, doc_info: dict) -> str:
    """The property matrix (times, parking, pets, breakfast) as it appears in its home document."""
    for name, doc in docs.items():
        if doc_info[name][1] == MATRIX_HOME:
            for item, _ in doc.iterate_items():
                if str(getattr(item, "label", "")) == "table":
                    table = compact_tables(item.export_to_markdown(doc=doc))
                    if table.startswith("| Property | Check-in"):
                        return table
    raise ValueError("Property matrix not found")


def section_documents(docs: dict, doc_info: dict) -> list[LCDocument]:
    """One LangChain document per numbered policy section, with its citation metadata."""
    matrix = property_matrix(docs, doc_info)
    sections = []
    for name, doc in docs.items():
        title, code = doc_info[name]
        # Page on which each heading appears, for the citation
        pages = {item.text.strip(): item.prov[0].page_no for item, _ in doc.iterate_items()
                 if str(getattr(item, "label", "")) == "section_header"}
        current = None                                    # the numbered section that is being filled
        for part in re.split(r"(?m)^## ", doc.export_to_markdown()):
            heading, _, body = part.partition("\n")
            heading, body = heading.strip(), compact_tables(body)
            if not body or is_cover_page(heading, body):
                continue
            # Keep the property matrix in one document only; the text around it stays
            if code != MATRIX_HOME and matrix in body:
                body = re.sub(r"\n{3,}", "\n\n", body.replace(matrix, "")).strip()
            if re.match(r"\d+\.", heading):               # numbered heading: a new policy section starts
                current = LCDocument(page_content=body, metadata={
                    "source": name, "document": title, "policy_code": code,
                    "section": heading, "page": pages[heading]})
                sections.append(current)
            elif current is not None:                     # call-out box: keep it with the section it follows
                current.page_content += f"\n\n**{heading}**\n{body}"
            else:
                raise ValueError(f"{code}: text under '{heading}' comes before the first numbered section")
    return sections


def add_header(chunk: LCDocument) -> LCDocument:
    """Start the chunk with 'document > section', so that its text says what it is about."""
    header = f"{chunk.metadata['document']} > {chunk.metadata['section']}"
    chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunk


def build_index(chunks: list[LCDocument], embedding_model: HuggingFaceEmbeddings) -> FAISS:
    """Embed the chunks and store them in FAISS. Fixed IDs keep the chunk names the same in every run."""
    return FAISS.from_documents(documents=chunks, embedding=embedding_model,
                                ids=[f"chunk-{number:03d}" for number in range(len(chunks))])



if __name__ == "__main__":
    pdf_folder, output_folder = sys.argv[1:3]
    converter = DocumentConverter()
    docs = {name: converter.convert(f"{pdf_folder}/{name}").document for name in DOC_INFO}
    splitter = make_splitter(CHUNK_SIZE, CHUNK_OVERLAP)
    chunks = [add_header(chunk) for chunk in splitter.split_documents(section_documents(docs, DOC_INFO))]
    embeddings = HuggingFaceEmbeddings(model_name=CONFIG["embed_model"],
                                       model_kwargs={"device": "cpu", "revision": CONFIG["embed_revision"]},
                                       encode_kwargs={"normalize_embeddings": True})
    embeddings._client.max_seq_length = CONFIG["max_seq_length"]
    build_index(chunks, embeddings).save_local(output_folder)
    print(f"{len(chunks)} chunks written to {output_folder}")
