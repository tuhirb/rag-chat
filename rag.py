import anthropic
import chromadb
import PyPDF2
import os
import sys
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()
client = anthropic.Anthropic()
chroma_client = chromadb.PersistentClient(path=".chromadb")

COLLECTION_NAME = "documents"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def extract_text_from_pdf(path):
    text = ""
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

def extract_text_from_txt(path):
    with open(path, "r", errors="ignore") as f:
        return f.read()

def chunk_text(text, source):
    words = text.split()
    chunks = []
    ids = []
    metadatas = []
    i = 0
    chunk_num = 0
    while i < len(words):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        chunks.append(chunk)
        ids.append(f"{source}_{chunk_num}")
        metadatas.append({"source": source, "chunk": chunk_num})
        i += CHUNK_SIZE - CHUNK_OVERLAP
        chunk_num += 1
    return chunks, ids, metadatas

def load_documents(docs_folder="documents"):
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    existing = set(collection.get()["ids"])

    files = [f for f in os.listdir(docs_folder)
             if f.endswith(".pdf") or f.endswith(".txt")]

    if not files:
        console.print("[red]No .pdf or .txt files found in the documents/ folder.[/red]")
        sys.exit(1)

    new_files = 0
    for filename in files:
        path = os.path.join(docs_folder, filename)
        if f"{filename}_0" in existing:
            console.print(f"[dim]Already indexed: {filename}[/dim]")
            continue

        console.print(f"[green]Indexing:[/green] {filename}...")
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(path)
        else:
            text = extract_text_from_txt(path)

        if not text.strip():
            console.print(f"[yellow]Warning: No text extracted from {filename}[/yellow]")
            continue

        chunks, ids, metadatas = chunk_text(text, filename)
        collection.add(documents=chunks, ids=ids, metadatas=metadatas)
        console.print(f"[dim]  → {len(chunks)} chunks indexed[/dim]")
        new_files += 1

    if new_files > 0:
        console.print(f"\n[green]Indexed {new_files} new file(s)[/green]")
    else:
        console.print(f"\n[dim]All files already indexed[/dim]")

    return collection

def search(collection, query, n_results=5):
    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count())
    )
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return chunks, sources

def chat(collection):
    console.print()
    console.rule("[bold]RAG Document Chat[/bold]")
    console.print("[dim]Ask questions about your documents. Type 'quit' to exit.[/dim]\n")

    history = []

    while True:
        query = Prompt.ask("[bold cyan]You[/bold cyan]")

        if query.lower() in ("quit", "exit", "q"):
            console.print("\n[dim]Bye![/dim]")
            break

        if not query.strip():
            continue

        chunks, sources = search(collection, query)
        unique_sources = list(set(sources))
        context = "\n\n---\n\n".join(chunks)

        system_prompt = f"""You are a helpful assistant that answers questions based on the provided document excerpts.

IMPORTANT RULES:
- Only answer based on the context provided below
- If the answer isn't in the context, say "I couldn't find that in the documents"
- Always mention which document(s) your answer comes from
- Be concise and accurate

CONTEXT FROM DOCUMENTS:
{context}"""

        history.append({"role": "user", "content": query})

        console.print(f"[dim]Searching {unique_sources}...[/dim]")
        console.print()
        console.print("[bold]Claude:[/bold] ", end="")

        full_response = ""
        with client.messages.stream(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=system_prompt,
            messages=history
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
                full_response += text

        print()
        console.print(f"\n[dim]Sources: {', '.join(unique_sources)}[/dim]\n")

        history.append({"role": "assistant", "content": full_response})

if __name__ == "__main__":
    console.print("\n[bold]Loading and indexing documents...[/bold]")
    collection = load_documents()
    chat(collection)