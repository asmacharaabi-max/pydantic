import os
import json
from pathlib import Path
from typing import List
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from pypdf import PdfReader
from bs4 import BeautifulSoup


# =====================================================
# Load Environment Variables
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found")


# =====================================================
# Pydantic Schema
# =====================================================

class DocumentMetadata(BaseModel):

    title: str = Field(
        ...,
        description="Document title"
    )

    author: str = Field(
        ...,
        description="Author name"
    )

    publication_date: str = Field(
        ...,
        description="Date in YYYY-MM-DD format"
    )

    keywords: List[str] = Field(
        ...,
        description="Document keywords"
    )

    document_type: str = Field(
        ...,
        description="report, article, whitepaper, research paper..."
    )
    @field_validator("title", "author")
    @classmethod
    def clean_strings(cls, v):
     return v.strip() if isinstance(v, str) else "Unknown"


# =====================================================
# Parser
# =====================================================

parser = JsonOutputParser(
    pydantic_object=DocumentMetadata
)


# =====================================================
# Prompt
# =====================================================

prompt = PromptTemplate(
    template="""
You are a metadata extraction expert.

Extract the following fields:

1. title
2. author
3. publication_date
4. keywords
5. document_type

Rules:

- publication_date must be YYYY-MM-DD
- keywords must be a list
- If text comes from HTML (contains webpage-like structure), classify as "web article".
- If information is missing, use:
  "Unknown"

Return ONLY valid JSON.

{format_instructions}

DOCUMENT:

{document_text}
""",
    input_variables=["document_text"],
    partial_variables={
        "format_instructions":
            parser.get_format_instructions()
    }
)


# =====================================================
# Groq LLM
# =====================================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3
)


# =====================================================
# Document Readers
# =====================================================

def read_pdf(file_path):

    reader = PdfReader(file_path)

    page = reader.pages[0]
    text = page.extract_text()

    return text


def read_txt(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def read_html(file_path):

    with open(file_path, "r", encoding="utf-8") as f:

        soup = BeautifulSoup(
            f.read(),
            "html.parser"
        )

        return soup.get_text(separator=" ")


def load_document(file_path):

    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        return read_pdf(file_path)

    elif suffix == ".txt":
        return read_txt(file_path)

    elif suffix in [".html", ".htm"]:
        return read_html(file_path)

    else:
        raise ValueError(
            f"Unsupported format: {suffix}"
        )


# =====================================================
# Extraction Pipeline
# =====================================================

def extract_metadata(document_text):

    chain = prompt | llm | parser

    result = chain.invoke(
        {"document_text": document_text}
    )

    validated = DocumentMetadata.model_validate(
        result
    )

    return validated


# =====================================================
# Batch Processing
# =====================================================

def process_documents(folder_path):

    valid_records = []

    rejected_records = []

    folder_path = Path(folder_path)

    files = [
        file for file in folder_path.iterdir()
        if file.is_file()
    ]    
    for file in files:

        print(f"\nProcessing: {file.name}")

        try:

            document_text = load_document(file)

            metadata = extract_metadata(
                document_text
            )

            valid_records.append(
                metadata.model_dump()
            )

            print("SUCCESS")

        except ValidationError as e:

            rejected_records.append(
                {
                    "file": file.name,
                    "error": str(e)
                }
            )

            print("VALIDATION FAILED")

        except Exception as e:

            rejected_records.append(
                {
                    "file": file.name,
                    "error": str(e)
                }
            )

            print("PROCESSING FAILED")

    return valid_records, rejected_records


# =====================================================
# Save Results
# =====================================================

def save_outputs(
        valid_records,
        rejected_records):

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    # JSON

    with open(
        "outputs/metadata.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            valid_records,
            f,
            indent=4,
            ensure_ascii=False
        )

    # CSV

    pd.DataFrame(
        valid_records
    ).to_csv(
        "outputs/metadata.csv",
        index=False
    )

    # Rejected

    with open(
        "outputs/rejected_records.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            rejected_records,
            f,
            indent=4
        )


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    valid_records, rejected_records = (
        process_documents("docs")
    )

    save_outputs(
        valid_records,
        rejected_records
    )

    print("\n===================================")
    print(f"Valid records   : {len(valid_records)}")
    print(f"Rejected records: {len(rejected_records)}")
    print("===================================")