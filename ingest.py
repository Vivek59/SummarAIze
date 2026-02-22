# from dotenv import load_dotenv
# load_dotenv()

from pathlib import Path
import hashlib
import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# =================================================
# 1. Load PDFs using pdfplumber directly (more robust)
# =================================================
data_path = Path("data")
documents = []

pdf_files = list(data_path.glob("**/*.pdf"))
print(f"📄 Found {len(pdf_files)} PDF files")

for pdf_path in pdf_files:
    print(f"  Loading: {pdf_path.name}")
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    text = page.extract_text() or ""
                except Exception as page_err:
                    print(f"    ⚠️ Page {page_num} error: {page_err}")
                    text = ""
                if text.strip():
                    source_path = pdf_path.resolve()
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source": str(source_path),
                            "doc_id": source_path.stem,
                            "page": page_num,
                            "checksum": hashlib.md5(text.encode("utf-8")).hexdigest()
                        }
                    )
                    documents.append(doc)
    except Exception as e:
        print(f"  ⚠️ Error loading {pdf_path.name}: {e}")

if not documents:
    raise ValueError("❌ No PDF documents found in data/")

print(f"📄 Loaded {len(documents)} pages")

# =================================================
# 2. Chunking (NER + QA OPTIMIZED)
# =================================================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

for idx, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = idx

print(f"🧩 Created {len(chunks)} chunks")

# =================================================
# 3. Embeddings (LOCAL & FREE)
# =================================================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =================================================
# 4. Vector Store (FAISS)
# =================================================
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")

# =================================================
# 5. Verification
# =================================================
sources = sorted({doc.metadata["source"] for doc in documents})

print("\n📁 PDFs indexed:")
for src in sources:
    print(" -", src)

print("\n✅ Indexing complete (NER + LangGraph ready)")
