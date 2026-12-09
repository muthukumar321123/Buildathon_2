
"""
CommercePilot AI - Document Loading and Chunking.

Loads product FAQs, buying guides and support policies.

Product FAQ documents are split into individual
question-and-answer chunks.

Buying guides and support policies are retained
as complete documents.
"""

import json
import re

from pathlib import Path
from collections import Counter

from services.excel_service import excel_service


ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE_DIR = ROOT / "knowledge_base"

OUTPUT_DIR = ROOT / "rag" / "index"

OUTPUT_FILE = OUTPUT_DIR / "chunks.json"


class DocumentLoader:

    def __init__(
        self,
        knowledge_base_dir=KNOWLEDGE_BASE_DIR
    ):

        self.knowledge_base_dir = Path(
            knowledge_base_dir
        )

        self.product_map = {}

    def load_product_catalogue(self):

        """Load product metadata from Excel."""

        products = excel_service.read_records(
            "products.xlsx"
        )

        self.product_map = {
            product["product_id"]: product
            for product in products
        }

        print(
            f"Product catalogue loaded: "
            f"{len(self.product_map)} products"
        )

    @staticmethod
    def read_document(file_path):

        """Read a Markdown document."""

        content = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not content:

            raise ValueError(
                f"Empty document: {file_path}"
            )

        return content

    @staticmethod
    def get_title(content, fallback):

        """Extract the first Markdown H1 heading."""

        match = re.search(
            r"^#\s+(.+)$",
            content,
            flags=re.MULTILINE
        )

        if match:
            return match.group(1).strip()

        return fallback

    def get_source(self, file_path):

        """Create a portable source reference."""

        relative_path = file_path.relative_to(
            self.knowledge_base_dir
        )

        return (
            "knowledge_base/"
            + relative_path.as_posix()
        )

    def load_product_faqs(self):

        """Split product FAQs into Q&A chunks."""

        chunks = []

        products_dir = (
            self.knowledge_base_dir / "products"
        )

        files = sorted(
            products_dir.glob("*.md")
        )

        for file_path in files:

            product_id = file_path.stem.upper()

            product = self.product_map.get(
                product_id
            )

            if product is None:

                raise ValueError(
                    f"Unknown product: {product_id}"
                )

            content = self.read_document(
                file_path
            )

            # Identify headings such as:
            # ## Q1: What is the warranty?
            pattern = (
                r"^##[ \t]+Q(\d+):[ \t]*(.+?)[ \t]*$"
            )

            matches = list(
                re.finditer(
                    pattern,
                    content,
                    flags=re.MULTILINE
                )
            )

            if len(matches) != 10:

                raise ValueError(
                    f"{product_id}: Expected 10 FAQs, "
                    f"found {len(matches)}"
                )

            question_numbers = [
                int(match.group(1))
                for match in matches
            ]

            if question_numbers != list(range(1, 11)):

                raise ValueError(
                    f"Invalid FAQ numbering: {product_id}"
                )

            for index, match in enumerate(matches):

                question_number = int(
                    match.group(1)
                )

                question = match.group(2).strip()

                answer_start = match.end()

                if index + 1 < len(matches):

                    answer_end = (
                        matches[index + 1].start()
                    )

                else:

                    answer_end = len(content)

                answer = content[
                    answer_start:answer_end
                ].strip()

                if not question or not answer:

                    raise ValueError(
                        f"Empty FAQ: {product_id} "
                        f"Q{question_number}"
                    )

                chunk_text = (
                    f"Product ID: {product_id}\n"
                    f"Product: {product['name']}\n"
                    f"Brand: {product['brand']}\n"
                    f"Category: {product['category']}\n\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}"
                )

                chunk = {
                    "chunk_id": (
                        f"{product_id}-"
                        f"Q{question_number:02d}"
                    ),
                    "document_type": "product_faq",
                    "product_id": product_id,
                    "product_name": product["name"],
                    "category": product["category"],
                    "source": self.get_source(
                        file_path
                    ),
                    "question": question,
                    "text": chunk_text
                }

                chunks.append(chunk)

        print(
            f"Product FAQ documents: {len(files)}"
        )

        print(
            f"Product FAQ chunks: {len(chunks)}"
        )

        return chunks

    def load_general_documents(
        self,
        folder_name,
        document_type,
        prefix
    ):

        """Load buying guides or support policies."""

        chunks = []

        folder = (
            self.knowledge_base_dir / folder_name
        )

        files = sorted(folder.glob("*.md"))

        for file_path in files:

            content = self.read_document(
                file_path
            )

            title = self.get_title(
                content,
                file_path.stem
            )

            chunk = {
                "chunk_id": (
                    f"{prefix}-"
                    f"{file_path.stem.upper()}"
                ),
                "document_type": document_type,
                "product_id": None,
                "product_name": None,
                "category": None,
                "source": self.get_source(
                    file_path
                ),
                "question": title,
                "text": content
            }

            chunks.append(chunk)

        print(
            f"{document_type} documents: "
            f"{len(files)}"
        )

        return chunks

    def load_all_documents(self):

        """Load and combine all knowledge documents."""

        self.load_product_catalogue()

        product_chunks = self.load_product_faqs()

        buying_guide_chunks = (
            self.load_general_documents(
                folder_name="buying_guides",
                document_type="buying_guide",
                prefix="GUIDE"
            )
        )

        policy_chunks = (
            self.load_general_documents(
                folder_name="policies",
                document_type="support_policy",
                prefix="POLICY"
            )
        )

        return (
            product_chunks
            + buying_guide_chunks
            + policy_chunks
        )

    def validate_chunks(self, chunks):

        """Validate generated knowledge chunks."""

        if len(chunks) != 1020:

            raise ValueError(
                f"Expected 1020 chunks, "
                f"found {len(chunks)}"
            )

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if len(set(chunk_ids)) != len(chunk_ids):

            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        document_counts = Counter(
            chunk["document_type"]
            for chunk in chunks
        )

        expected_counts = {
            "product_faq": 1000,
            "buying_guide": 10,
            "support_policy": 10
        }

        if dict(document_counts) != expected_counts:

            raise ValueError(
                f"Invalid chunk distribution: "
                f"{document_counts}"
            )

        sources = {
            chunk["source"]
            for chunk in chunks
        }

        if len(sources) != 120:

            raise ValueError(
                f"Expected 120 unique sources, "
                f"found {len(sources)}"
            )

        product_counts = Counter(
            chunk["product_id"]
            for chunk in chunks
            if chunk["document_type"] == "product_faq"
        )

        if set(product_counts) != set(self.product_map):

            raise ValueError(
                "Product FAQ coverage mismatch."
            )

        if any(
            count != 10
            for count in product_counts.values()
        ):

            raise ValueError(
                "Each product must have exactly 10 FAQs."
            )

        for chunk in chunks:

            if not chunk["text"].strip():

                raise ValueError(
                    f"Empty chunk: {chunk['chunk_id']}"
                )

        print("PASS: Total chunk count")
        print("PASS: Unique chunk IDs")
        print("PASS: Document type distribution")
        print("PASS: All 120 sources represented")
        print("PASS: All 100 products covered")
        print("PASS: 10 FAQs per product")
        print("PASS: No empty chunks")

    @staticmethod
    def save_chunks(chunks):

        """Save chunks as portable JSON metadata."""

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        OUTPUT_FILE.write_text(
            json.dumps(
                chunks,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print(
            f"Chunks saved: {OUTPUT_FILE}"
        )


def main():

    print("=" * 60)
    print("COMMERCEPILOT AI - DOCUMENT CHUNKING")
    print("=" * 60)

    loader = DocumentLoader()

    chunks = loader.load_all_documents()

    loader.validate_chunks(chunks)

    loader.save_chunks(chunks)

    print("\nDOCUMENT SUMMARY")

    counts = Counter(
        chunk["document_type"]
        for chunk in chunks
    )

    for document_type, count in counts.items():

        print(f"{document_type}: {count}")

    print(f"Total chunks: {len(chunks)}")

    lengths = [
        len(chunk["text"])
        for chunk in chunks
    ]

    print(f"Minimum chunk characters: {min(lengths)}")
    print(f"Maximum chunk characters: {max(lengths)}")

    print(
        f"Average chunk characters: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print("\nSAMPLE PRODUCT FAQ CHUNK")

    print(
        json.dumps(
            chunks[0],
            indent=2,
            ensure_ascii=False
        )
    )

    print("=" * 60)
    print("SUCCESS: DOCUMENT CHUNKING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
