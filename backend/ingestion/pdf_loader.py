"""
Step-1: PDF Ingestion - backend/ingestion/pdf_loader.py

uses PyMuPDF(fitz) instead of PyPDF2

PyMuPDF correctly handles:
    - Multi-column layouts
    - Tables
    - Mixed Text+ images
    - Unicode Characters

For each page, we extract:
    - Clean text
    - Meta: filename, page number, total pages

If text is grabled -> the PDF is scanned -> You need OCR.
See the optional OCR section at the bottom.

"""

import fitz # for PyMuPDF
import os
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm #progress bar for large PDF batches

def extract_text_from_pdf(pdf_path:str) -> List[Dict[str, Any]]:
    """
    Extract text from a single PDF file, page by page.

    Returns a list of page dictionaries:
    [
        {
            "text": "extracted text ...",
            "metadata": {
                "filename":"The Bhagavad Gita.pdf",
                "page_number":1,
                "total_pages": 576,
                "source":"D:\hustle_2\Agentic AI\The Bhagavad Gita.pdf"
            }
        },
        ...
    ]
    
    """

    pages=[]
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found {pdf_path}")
    
    # Open PDF with PyMuPDF
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)

    print(f" Processing: {pdf_path.name} ({total_pages} pages)")

    for page_num in range(total_pages):
        page = doc[page_num]

        # Extract text 
        text = page.get_text("text")

        #skip blank pages
        if not text.strip():
            print(f" Skipping blank page {page_num + 1}")
            continue

        # Quick Sanity check : print first 500 chars of first page
        # to verify text extraction looks correct

        if page_num ==0:
            preview = text[:500].replace('\n', ' ')
            print(f" Page 1 preview: {preview[:100]}...")

        pages.append(
            {
                "text": text,
                "metadata":{
                    "filename": pdf_path.name,
                    "page_number": page_num+1,
                    "total_pages": total_pages,
                    "source": str(pdf_path),
                }
            }
        )
    doc.close()

    if not pages:
        print(f" No text extracted from {pdf_path.name}")
        print(f" This pdf appears to be scanned. Enable OCR")

    return pages


def load_pdf_directory(pdf_dir:str)-> List[Dict[str, Any]]:
    """
    Load all PDFs from a Directory.
    Returns a flat list of all pages across all PDFs.
    """

    pdf_dir = Path(pdf_dir)
    pdf_files = list(pdf_dir.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f" No PDF files found in: {pdf_dir}")
    
    print(f" Found {len(pdf_files)} PDF(s) in {pdf_dir}")

    all_pages = []
    for pdf_file in tqdm(pdf_files, desc="Loading PDFs"):
        try:
            pages = extract_text_from_pdf(str(pdf_file))
            all_pages.extend(pages)
        except Exception as e:
            print(f" Error Processing {pdf_file.name}: {e}")
            continue

    print(f"Total pages extracted: {len(all_pages)}")
    return all_pages

import pytesseract
from PIL import Image
import io

def extract_text_with_ocr(pdf_path: str)-> List[Dict[str, Any]]:
    """ Use OCR for scanned PDFs where text extraction returns garbage"""
    pages = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(300/72, 300/72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang = 'eng+hin')

        if text.strip():
            pages.append(
                {
                    "text": text,
                    "metadata":{
                        "filename":Path(pdf_path).name,
                        "page_number":page_num + 1,
                        "total_pages": len(doc),
                        "source": pdf_path,
                    }
                }
            )
    doc.close()
    return pages
