# Agentic RAG with LangGraph

An **Agentic Retrieval-Augmented Generation (RAG)** workflow built with **LangGraph**, **Groq**, **Pinecone**, **HuggingFace Embeddings**, and **Tavily Web Search**

Unlike standard linear RAG pipelines, this project uses an agentic state graph that dynamically routes questions, grades retrieved evidence, falls back to live web search when private knowledge base (KB) results are insufficient, rewrites queries on weak results, and avoids hallucinating when evidence is lacking.

---

## Architecture & Workflow

The pipeline is implemented as a LangGraph `StateGraph` using `AgentState`:

```mermaid
flowchart TD
    START([START]) --> route_question[route_question]
    route_question -- "kb" --> retrieve_kb[retrieve_kb]
    route_question -- "direct" --> direct_answer[direct_answer]
    direct_answer --> END([END])

    retrieve_kb --> grade_kb_evidence[grade_kb_evidence]
    grade_kb_evidence -- "good" --> generate_from_kb[generate_from_kb]
    grade_kb_evidence -- "weak" --> search_web[search_web]
    generate_from_kb --> END

    search_web --> grade_web_evidence[grade_web_evidence]
    grade_web_evidence -- "good" --> generate_from_web[generate_from_web]
    grade_web_evidence -- "weak & retry_count < 1" --> rewrite_query[rewrite_query]
    grade_web_evidence -- "weak & max retries reached" --> answer_insufficient[answer_insufficient]

    rewrite_query --> retrieve_kb
    generate_from_web --> END
    answer_insufficient --> END
```

### Graph Nodes

1. **`route_question`**: Uses structured JSON output (`RouteDecision`) to route domain/RAG queries to the private knowledge base (`kb`) and greetings or casual chat to `direct_answer` (`direct`).
2. **`retrieve_kb`**: Queries the Pinecone vector store (`k=4`) using `current_query`.
3. **`grade_kb_evidence`**: Evaluates retrieved KB chunks (`EvidenceGrade`: `good` or `weak`).
4. **`generate_from_kb`**: Generates a beginner-friendly answer strictly grounded in the retrieved Private KB context.
5. **`search_web`**: Falls back to **Tavily Search** (`max_results=5`) when Private KB evidence is graded `weak`.
6. **`grade_web_evidence`**: Grades the Tavily web search results (`good` or `weak`).
7. **`rewrite_query`**: Rewrites the query for better retrieval/search and loops back to `retrieve_kb` (up to `MAX_RETRIES = 1`).
8. **`generate_from_web`**: Generates an answer strictly from Tavily search context and includes useful source URLs.
9. **`direct_answer`**: Responds directly to simple conversational inputs.
10. **`answer_insufficient`**: Returns a safe fallback response when neither Private KB nor web search provides sufficient evidence.

---

## Tech Stack

- **Orchestration**: `langgraph`, `langchain-core`, `langchain-community`
- **LLM**: `langchain-groq` (`ChatGroq` with `openai/gpt-oss-20b`, `temperature=0`)
- **Embeddings**: `langchain-huggingface` & `sentence-transformers` (`sentence-transformers/all-MiniLM-L6-v2`, 384-dim normalized vectors)
- **Vector Database**: `pinecone` & `langchain-pinecone` (Serverless AWS `us-east-1`, cosine metric, index `agentic-rag-kb`, namespace `langgraph-agentic-rag`)
- **Web Search Fallback**: `langchain-tavily` (`TavilySearch`)
- **Document Loading & Splitting**: `WebBaseLoader` (`beautifulsoup4`) and `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`)

---

## Project Structure

```text
agentic-rag/
├── Agentic_RAG.ipynb   # Main notebook covering ingestion, indexing, graph construction, and queries
├── requirements.txt    # Python dependencies
├── .env                # API keys (ignored by git)
├── .gitignore          # Excludes .env and virtual environments
└── README.md           # Project documentation
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

On Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root with the following API keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

> If any key is missing from `.env`, the first code cell in `Agentic_RAG.ipynb` will prompt for it interactively via `getpass`.

---

## Usage

1. Open [Agentic_RAG.ipynb](Agentic_RAG.ipynb) in Jupyter or VS Code and select the `venv` Python kernel.
2. Run the setup cells to:
   - Load environment variables
   - Fetch and chunk the LangGraph Agentic RAG documentation (`https://docs.langchain.com/oss/python/langgraph/agentic-rag`)
   - Initialize `all-MiniLM-L6-v2` embeddings and create/load the `agentic-rag-kb` Pinecone index
   - Initialize `ChatGroq`, `TavilySearch`, and compile the LangGraph `app`
3. Query the agent using the helper function:

```python
result = ask_agent(
    "In Agentic RAG, what happens when retrieved documents are not relevant?"
)
```

`ask_agent` prints the question, the `source_used` (`private_kb`, `web_search`, `direct`, or `insufficient_evidence`), and the final grounded answer.
