# langchain-vex

LangChain integration for Vex -- the high-performance KV + Graph + Vector database.

Provides drop-in LangChain components that use Vex as the storage backend for vector search, knowledge graphs, semantic caching, and agent memory.

## Installation

```bash
pip install langchain-vex
```

## Components

### VexVectorStore

LangChain `VectorStore` implementation backed by Vex's HNSW index.

```python
from langchain_vex import VexVectorStore
from langchain_openai import OpenAIEmbeddings

vector_store = VexVectorStore(
    redis_url="redis://localhost:6380",
    embedding=OpenAIEmbeddings(),
    vector_field="embedding",       # Vex vector field name
    node_type="document",           # Graph node type for stored docs
)

# Add documents
vector_store.add_texts(
    texts=["Attention is all you need", "BERT is a language model"],
    metadatas=[{"year": 2017}, {"year": 2019}],
)

# Similarity search
results = vector_store.similarity_search("transformer architecture", k=5)

# Used in a chain
from langchain.chains import RetrievalQA
qa = RetrievalQA.from_chain_type(llm=llm, retriever=vector_store.as_retriever())
```

**Internally maps to:**
- `add_texts()` → `GRAPH.ADDNODE` + `GRAPH.SETPROP` + `GRAPH.SETVEC`
- `similarity_search()` → `GRAPH.VECSEARCH`
- `similarity_search_with_score()` → `GRAPH.VECSEARCH` (scores included)
- `delete()` → `GRAPH.DELNODE`

### VexGraphStore

LangChain `GraphStore` implementation backed by Vex's CSR graph engine.

```python
from langchain_vex import VexGraphStore

graph_store = VexGraphStore(redis_url="redis://localhost:6380")

# Add knowledge triples
graph_store.add_graph_documents([
    GraphDocument(
        nodes=[Node(id="alice", type="person"), Node(id="openai", type="org")],
        relationships=[Relationship(source="alice", target="openai", type="works_at")],
    )
])

# Query
results = graph_store.query("GRAPH.NEIGHBORS alice BOTH")
```

**Internally maps to:**
- `add_graph_documents()` → `GRAPH.UPSERT_NODE` + `GRAPH.UPSERT_EDGE`
- `query()` → pass-through RESP command

### VexGraphRAGRetriever

Combined vector search + graph expansion retriever. Uses `GRAPH.RAG` for single-command retrieval.

```python
from langchain_vex import VexGraphRAGRetriever

retriever = VexGraphRAGRetriever(
    redis_url="redis://localhost:6380",
    embedding=OpenAIEmbeddings(),
    vector_field="embedding",
    k=5,
    depth=2,                        # Graph expansion depth
    direction="BOTH",
    format="subgraph",              # Return full subgraph
)

# Use in a chain
from langchain.chains import RetrievalQA
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
answer = qa.invoke("How do transformer attention mechanisms work?")
```

**Internally maps to:** `GRAPH.RAG` with all parameters.

### VexSemanticCache

LangChain `BaseCache` implementation using Vex's semantic cache.

```python
from langchain_vex import VexSemanticCache
from langchain.globals import set_llm_cache

set_llm_cache(VexSemanticCache(
    redis_url="redis://localhost:6380",
    embedding=OpenAIEmbeddings(),
    threshold=0.95,
    ttl=3600,
))

# All LangChain LLM calls now use semantic caching
from langchain_openai import ChatOpenAI
llm = ChatOpenAI()
llm.invoke("What is the capital of France?")  # → LLM call, cached
llm.invoke("Capital of France?")              # → cache hit, no LLM call
```

**Internally maps to:**
- Lookup: `CACHE.SEMGET`
- Store: `CACHE.SEMSET`

### VexMemory

LangChain `BaseMemory` implementation for persistent agent memory across sessions.

```python
from langchain_vex import VexMemory

memory = VexMemory(
    redis_url="redis://localhost:6380",
    embedding=OpenAIEmbeddings(),
    agent_id="agent:assistant",
    memory_key="history",
    k=10,                           # Memories to recall per turn
)

# Use in a chain
from langchain.chains import ConversationChain
chain = ConversationChain(llm=llm, memory=memory)
chain.invoke("I prefer Python over Java")
# → Stores as semantic memory

# Later session
chain.invoke("What language should I use for this project?")
# → Recalls: "User prefers Python over Java"
```

**Internally maps to:**
- Store: `MEMORY.STORE`
- Recall: `MEMORY.RECALL`
- Context: `MEMORY.CONTEXT`

---

## Architecture

```
┌─────────────────────────────────────────┐
│            LangChain Application        │
│                                         │
│  RetrievalQA ─► VexGraphRAGRetriever    │
│  ConversationChain ─► VexMemory         │
│  set_llm_cache() ─► VexSemanticCache    │
│  GraphQA ─► VexGraphStore               │
│                                         │
└──────────────────┬──────────────────────┘
                   │ redis-py (RESP)
                   ▼
┌─────────────────────────────────────────┐
│              Vex Engine                 │
│  KV + Graph + Vector + Memory + Cache   │
└─────────────────────────────────────────┘
```

All components use `redis-py` under the hood -- Vex is RESP-compatible, so no custom client library is needed. The adapters translate LangChain's abstract interfaces into Vex RESP commands.

---

## Scope

| Component | LangChain Interface | Vex Commands Used | Lines (est.) |
|-----------|-------------------|-------------------|--------------|
| VexVectorStore | `VectorStore` | GRAPH.ADDNODE, SETVEC, VECSEARCH, DELNODE | ~120 |
| VexGraphStore | `GraphStore` | GRAPH.UPSERT_NODE, UPSERT_EDGE, TRAVERSE | ~80 |
| VexGraphRAGRetriever | `BaseRetriever` | GRAPH.RAG | ~60 |
| VexSemanticCache | `BaseCache` | CACHE.SEMSET, CACHE.SEMGET | ~80 |
| VexMemory | `BaseMemory` | MEMORY.STORE, MEMORY.RECALL | ~80 |
| **Total** | | | **~420 lines** |

---

## Pros

- **Largest LLM framework**: LangChain has 100K+ GitHub stars and is the most widely used LLM orchestration framework. Being listed as a LangChain integration gives Vex immediate visibility.
- **Drop-in replacement**: Users of LangChain + Pinecone/Redis/Neo4j can swap to Vex by changing one import. Zero refactoring.
- **All four interfaces in one package**: Vector store, graph store, semantic cache, and memory -- all backed by one Vex instance. Competitors need 3-4 separate integrations.
- **Thin adapter**: ~420 lines of Python. Low maintenance burden. No complex logic -- just translating interfaces to RESP commands.
- **Uses redis-py**: No custom client library. Benefit from redis-py's connection pooling, retry logic, and battle-tested RESP implementation.

## Cons

- **LangChain API churn**: LangChain changes APIs frequently (v0.1 → v0.2 → v0.3 had breaking changes). The adapter needs maintenance to track upstream.
- **LangChain abstractions may not expose all Vex features**: `VectorStore.similarity_search()` doesn't support graph expansion depth, edge type filters, or subgraph format. `VexGraphRAGRetriever` fills this gap but isn't part of LangChain's standard interfaces.
- **Testing requires running Vex**: Integration tests need a live Vex instance. CI pipeline must include Vex startup.
- **Depends on Vex's new commands being implemented**: `VexSemanticCache` needs `CACHE.SEM*` commands, `VexMemory` needs `MEMORY.*` commands. These must be built in Vex first.

## Limitations

- **Python only**: LangChain is Python. TypeScript users need a separate integration (or use MCP).
- **No connection pool sharing**: Each component creates its own redis-py connection. In a single app using all four components, that's 4 connection pools to the same Vex instance. Mitigation: accept a shared `redis.Redis` client.
- **LangChain's `GraphStore` interface is minimal**: It doesn't support weighted edges, typed traversals, or shortest path queries. Full graph capabilities require dropping to raw Vex commands.
