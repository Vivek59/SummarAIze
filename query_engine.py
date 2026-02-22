# from dotenv import load_dotenv
# load_dotenv()

import re
import torch
from typing import Dict, List, Set, TypedDict, Optional, Any

import spacy
from langgraph.graph import StateGraph, END

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

# =========================================================
# GPU DETECTION
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🖥️ Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# =========================================================
# 0. GLOBAL STATE TYPE (LangGraph)
# =========================================================
class RAGState(TypedDict):
    question: str
    mode: Optional[str]
    docs: List[Any]
    answer: Optional[str]
    results: List[Any]
    metrics: Dict[str, Any]
    retrieval_scores: List[Dict[str, Any]]

# =========================================================
# 1. LAZY LOADING - Models load on first use
# =========================================================
_nlp = None
_embeddings = None
_db = None
_all_sources = None

def get_nlp():
    global _nlp
    if _nlp is None:
        print("Loading spaCy model...")
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

def get_db():
    global _embeddings, _db, _all_sources
    if _db is None:
        print(f"Loading embeddings model on {DEVICE}...")
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": DEVICE},
            encode_kwargs={"device": DEVICE, "batch_size": 32}
        )
        print("Loading FAISS index...")
        _db = FAISS.load_local(
            "faiss_index",
            _embeddings,
            allow_dangerous_deserialization=True
        )
        _all_sources = sorted({
            doc.metadata.get("source")
            for doc in _db.docstore._dict.values()
        })
        print(f"✅ Loaded {len(_db.docstore._dict)} chunks from {len(_all_sources)} documents")
    return _db

def get_all_sources():
    get_db()  # Ensure db is loaded
    return _all_sources

# =========================================================
# 3. Local LLM
# =========================================================
llm = ChatOllama(
    model="llama3",
    temperature=0
)

# =========================================================
# 4. MODE DETECTION NODE
# =========================================================
def detect_mode_node(state: RAGState) -> RAGState:
    q = state["question"].lower()

    # Use extraction modes only for explicit "list all" or "extract all" requests
    if any(k in q for k in ["list all", "extract all", "show all"]):
        if any(k in q for k in ["email", "phone", "contact"]):
            state["mode"] = "EXTRACT_CONTACTS"
        elif "project" in q:
            state["mode"] = "EXTRACT_PROJECTS"
        else:
            state["mode"] = "QA"
    else:
        # Default: Use QA for ALL questions (generic RAG)
        state["mode"] = "QA"

    return state

# =========================================================
# 5. RETRIEVAL NODE (GPU ACCELERATED)
# =========================================================
def retrieve_node(state: RAGState) -> RAGState:
    question = state["question"]
    db = get_db()
    
    # Get total chunks - retrieve ALL for small document sets
    total_chunks = len(db.docstore._dict)
    k_value = min(total_chunks, 50)  # Get all chunks up to 50
    
    docs_with_scores = db.similarity_search_with_score(
        question,
        k=k_value
    )
    
    # Sort by relevance
    docs_with_scores.sort(key=lambda x: x[1])
    filtered_docs = [doc for doc, _ in docs_with_scores]
    
    state["docs"] = filtered_docs
    state["retrieval_scores"] = [
        {"score": float(round(score, 3)), "source": doc.metadata.get("source")}
        for doc, score in docs_with_scores[:10]
    ]
    print(f"📚 Retrieved {len(filtered_docs)} chunks from {len(set(d.metadata.get('source') for d in filtered_docs))} documents")
    return state

# =========================================================
# 6. NER-BASED CONTACT EXTRACTION NODE
# =========================================================
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_REGEX = re.compile(r"\+?\d{10,13}")

def extract_contacts_ner_node(state: RAGState) -> RAGState:
    results = []
    evidence = 0
    nlp = get_nlp()

    for doc in state["docs"]:
        text = doc.page_content
        source = doc.metadata.get("source")

        emails = EMAIL_REGEX.findall(text)
        phones = PHONE_REGEX.findall(text)

        doc_ents = nlp(text).ents
        persons = {ent.text for ent in doc_ents if ent.label_ == "PERSON"}

        for name in persons or {"Unknown"}:
            if emails or phones:
                evidence += len(emails) + len(phones)
                results.append({
                    "name": name,
                    "emails": list(set(emails)),
                    "phones": list(set(phones)),
                    "documents": [source]
                })

    state["results"] = results
    state["metrics"] = {
        "extraction_confidence": round(min(1.0, evidence / 5), 2),
        "documents_used": len({d.metadata.get("source") for d in state["docs"]})
    }
    return state

# =========================================================
# 7. NER-BASED NAME/PERSON EXTRACTION NODE
# =========================================================
def extract_names_ner_node(state: RAGState) -> RAGState:
    """Extract all person names from documents using spaCy NER."""
    all_names = set()
    name_sources = {}  # Track which document each name appears in
    nlp = get_nlp()
    
    for doc in state["docs"]:
        text = doc.page_content
        source = doc.metadata.get("source", "Unknown")
        # Get document name from path
        doc_name = source.split("\\")[-1] if "\\" in source else source.split("/")[-1]
        page = doc.metadata.get("page", "N/A")
        
        # Extract PERSON entities using spaCy
        spacy_doc = nlp(text)
        for ent in spacy_doc.ents:
            if ent.label_ == "PERSON":
                name = ent.text.strip()
                # Filter out noise (single chars, numbers, etc.)
                if len(name) > 2 and not name.isdigit():
                    all_names.add(name)
                    if name not in name_sources:
                        name_sources[name] = []
                    source_info = f"{doc_name} (Page {page})"
                    if source_info not in name_sources[name]:
                        name_sources[name].append(source_info)
    
    # Build results list
    results = [
        {
            "name": name,
            "found_in": name_sources.get(name, [])
        }
        for name in sorted(all_names)
    ]
    
    state["results"] = results
    state["answer"] = f"Found {len(results)} people in the documents: {', '.join(sorted(all_names))}" if results else "No person names found in the documents."
    state["metrics"] = {
        "names_found": len(results),
        "documents_searched": len({d.metadata.get("source") for d in state["docs"]})
    }
    return state

# =========================================================
# 8. NER-BASED PROJECT EXTRACTION NODE
# =========================================================
PROJECT_KEYWORDS = {"system", "platform", "application", "tool", "dashboard"}

def extract_projects_ner_node(state: RAGState) -> RAGState:
    results = set()
    nlp = get_nlp()

    for doc in state["docs"]:
        text = doc.page_content
        source = doc.metadata.get("source")

        for sent in nlp(text).sents:
            if any(k in sent.text.lower() for k in PROJECT_KEYWORDS):
                results.add((sent.text.strip(), source))

    state["results"] = [
        {"project_name": name, "document": src, "confidence": 0.75}
        for name, src in results
    ]

    state["metrics"] = {
        "projects_found": len(state["results"]),
        "documents_used": len({d.metadata.get("source") for d in state["docs"]})
    }
    return state

# =========================================================
# 9. QA NODE (GPU ACCELERATED)
# =========================================================
qa_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""Answer the question using ONLY the context below. 
Be thorough - include ALL relevant information from ALL documents.
For questions about names or people, list EVERY person mentioned.

Context:
{context}

Question: {question}

Answer:"""
)

def build_context(docs, max_chars=8000):
    """Build comprehensive context covering all documents."""
    blocks = []
    total = 0
    seen_sources = set()
    
    # Ensure we get content from ALL source documents
    for d in docs:
        content = d.page_content.strip()
        source = d.metadata.get("source", "Unknown")
        doc_name = source.split("\\")[-1] if "\\" in source else source.split("/")[-1]
        page = d.metadata.get("page", "N/A")
        seen_sources.add(doc_name)
        
        block = f"[{doc_name} | Page {page}]\n{content}"
        if total + len(block) > max_chars:
            break
        blocks.append(block)
        total += len(block)
    
    print(f"📄 Context includes {len(seen_sources)} documents, {len(blocks)} chunks, {total} chars")
    return "\n---\n".join(blocks)

def qa_node(state: RAGState) -> RAGState:
    context = build_context(state["docs"])
    
    # Handle empty context
    if not context.strip():
        state["answer"] = "No relevant information found in the documents for this question."
        state["results"] = []
        state["metrics"] = {
            "retrieved_chunks": 0,
            "documents_used": 0,
            "context_length": 0
        }
        return state
    
    response = llm.invoke(
        qa_prompt.format(
            context=context,
            question=state["question"]
        )
    )

    state["answer"] = response.content.strip()
    state["results"] = []
    state["metrics"] = {
        "retrieved_chunks": len(state["docs"]),
        "documents_used": len({d.metadata.get("source") for d in state["docs"]}),
        "context_length": len(context),
        "retrieval_scores": state.get("retrieval_scores", [])
    }
    return state

# =========================================================
# 9. ROUTER NODE
# =========================================================
def router(state: RAGState):
    return state["mode"]

# =========================================================
# 10. LANGGRAPH DEFINITION
# =========================================================
graph = StateGraph(RAGState)

graph.add_node("detect_mode", detect_mode_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("extract_contacts", extract_contacts_ner_node)
graph.add_node("extract_projects", extract_projects_ner_node)
graph.add_node("qa", qa_node)

graph.set_entry_point("detect_mode")
graph.add_edge("detect_mode", "retrieve")

graph.add_conditional_edges(
    "retrieve",
    router,
    {
        "EXTRACT_CONTACTS": "extract_contacts",
        "EXTRACT_PROJECTS": "extract_projects",
        "QA": "qa"  # Default path for ALL questions
    }
)

graph.add_edge("extract_contacts", END)
graph.add_edge("extract_projects", END)
graph.add_edge("qa", END)

app_graph = graph.compile()

# =========================================================
# 11. PUBLIC ENTRY POINT
# =========================================================
def run_query(question: str) -> Dict:
    state = app_graph.invoke({
        "question": question,
        "docs": [],
        "mode": None,
        "answer": None,
        "results": [],
        "metrics": {},
        "retrieval_scores": []  # Added missing field
    })

    return {
        "mode": state["mode"],
        "answer": state.get("answer"),
        "results": state.get("results", []),
        "metrics": state.get("metrics", {}),
        "sources": sorted({d.metadata.get("source") for d in state["docs"]})
    }
