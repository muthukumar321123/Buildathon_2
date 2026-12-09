# CommercePilot AI

**Shop smarter. Get supported faster.**

An agentic e-commerce support application that combines intelligent product discovery, shopping cart management, order tracking, grounded product assistance and consent-based human support escalation in a single Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.12-blue) ![CrewAI](https://img.shields.io/badge/CrewAI-Hierarchical-0f766e) ![MCP](https://img.shields.io/badge/MCP-Excel-059669) ![RAG](https://img.shields.io/badge/RAG-FAISS-0f766e) ![Tests](https://img.shields.io/badge/Automated%20tests-25%20passed-brightgreen)

## Problem and solution

Online shoppers often need to navigate separate catalogue, cart, tracking and support interfaces. CommercePilot AI provides a conversational entry point that routes requests to specialized agents, retrieves current transactional data through MCP tools, grounds support answers in a curated knowledge base, and escalates unresolved issues to a human support team with customer consent.

## Key features

| Feature | Implementation |
|---|---|
| Intelligent orchestration | CrewAI `Process.hierarchical` with a Managing Agent and two specialists |
| Product discovery | Natural-language searches by category, brand, price and availability; searchable catalogue |
| Shopping cart | Add, increment, update, remove and clear items; repeated additions update the existing product row |
| Order tracking | Customer-specific orders, tracking references, estimated delivery and seven-stage graphical timeline |
| PONR | Status-based Point of No Return indicators and modification eligibility information |
| Product support | FAISS retrieval-augmented generation (RAG) for warranties, features, compatibility, troubleshooting and buying guidance |
| Human escalation | Gmail SMTP notification following explicit confirmation, with basic duplicate prevention |
| Conversation context | Bounded recent conversation history, contextual follow-ups and New Chat reset |
| Dashboard | Premium Emerald & Teal three-column Streamlit interface with catalogue, chat, FAQ, orders and cart |

## Architecture

```mermaid
flowchart TD
    U[Customer] --> UI[Streamlit dashboard]
    UI --> API[FastAPI]
    API --> M[Managing Agent]
    subgraph CrewAI hierarchical crew
        M -->|Delegate transactional requests| O[Order Agent]
        M -->|Delegate knowledge and support requests| S[Support Agent]
        O -->|Verified results| M
        S -->|Grounded results| M
    end
    O --> MCP[MCP server - stdio]
    MCP --> EX[Excel services]
    EX --> DATA[(Excel workbooks)]
    S --> RAG[FAQ RAG tool]
    RAG --> FAISS[(FAISS vector index)]
    KB[Markdown knowledge base] --> EMB[OpenAI embeddings]
    EMB --> FAISS
    S -->|Explicit customer consent| G[Gmail escalation tool]
    G --> H[Human support team]
    M --> API
    API --> UI
    API -->|Read-only dashboard endpoints| EX
    API -->|FAQ browsing| FAISS
```

The FAQ browsing endpoint reads generated chunk metadata alongside the FAISS index; semantic retrieval uses the vector index itself. Excel is the transactional store, while FAISS is used only for knowledge retrieval.

### Agent responsibilities

| Agent | Responsibilities | Tools |
|---|---|---|
| Managing Agent | Understand intent, resolve context, delegate tasks, combine specialist results | CrewAI delegation |
| Order Agent | Product discovery, stock and price lookup, cart operations, customer orders and tracking | Customer-scoped MCP business tools |
| Support Agent | Product knowledge, warranty, compatibility, troubleshooting, recommendations and human escalation | FAQ RAG tool and Gmail escalation tool |

Mixed requests (for example, price, stock and warranty) can be delegated to both specialists and consolidated into a single answer. The manager does not directly perform Excel writes. The Support Agent does not act as the transactional source of truth.

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit, Python, HTML/CSS |
| Backend | FastAPI, Uvicorn, Pydantic |
| Agent framework | CrewAI hierarchical process |
| LLM | OpenAI `gpt-4o-mini` (configurable) |
| Tool protocol | Model Context Protocol (MCP), stdio transport |
| Transactional storage | Excel `.xlsx`, openpyxl, file locking |
| Knowledge retrieval | FAISS, NumPy, OpenAI `text-embedding-3-small` |
| Human escalation | Gmail SMTP over SSL |
| Testing | pytest and manual end-to-end scenarios |

## Dataset

All catalogue and customer records are fictional and intended for demonstration.

| Dataset | Size |
|---|---:|
| Products | 100 |
| Product categories | 10 |
| Demo customers | 50 |
| Orders | 250 |
| Knowledge documents | 120 |
| Searchable knowledge chunks | 1,020 |

The seed cart starts empty. Runtime workbooks are initialized from the seed data and maintained separately, so demonstration cart changes do not modify the original dataset.

## Project structure

```text
commercepilot-ai/
├── agents/              # Managing, Order and Support agents; crew orchestration
├── api/                 # FastAPI application
├── frontend/            # Streamlit app.py
├── mcp_server/          # MCP server and transactional tools
├── services/            # Excel, cart, product, order, runtime and support services
├── tools/               # RAG and Gmail tools
├── rag/                 # Document loading, embeddings, vector index and retrieval
├── data/                # Synthetic Excel seed workbooks
├── knowledge_base/      # Product FAQs, buying guides and policies
├── scripts/             # Data utilities and automated tests
├── runtime/             # Generated local runtime data (gitignored)
├── .env.example         # Environment configuration template
├── .gitignore
├── requirements.txt
└── README.md
```

## Getting started

### 1. Prerequisites

- Python 3.12 (developed using Python 3.12.10)
- Git
- OpenAI API key with available API credits
- Internet access for OpenAI requests and optional Gmail delivery
- Gmail account with an app password and an authorized support recipient, if testing live escalation

### 2. Clone and install

Clone this repository using its GitHub **Code** button, then open a PowerShell terminal in the cloned project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 3. Configure environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
GMAIL_SENDER=
GMAIL_APP_PASSWORD=
SUPPORT_TEAM_EMAIL=
API_BASE_URL=http://127.0.0.1:8000
APP_ENV=development
CREWAI_DISABLE_TELEMETRY=true
```

Provide your own credentials. Gmail credentials are needed for live escalation, not ordinary catalogue browsing. Use a controlled test recipient. Never commit `.env` or real credentials.

### 4. Prepare the knowledge index

From the project root, with the virtual environment active and OpenAI credentials configured:

```powershell
python -m rag.document_loader
python -m rag.embedding_service
python -m rag.vector_store
```

The generated files under `rag/index/` are excluded from Git. Build the index locally before using FAQ browsing or semantic retrieval. Embedding generation and AI requests may incur API charges.

The four synthetic seed workbooks (`products.xlsx`, `customers.xlsx`, `orders.xlsx`, `cart.xlsx`) should be present in `data/`. The application initializes runtime copies on startup.

### 5. Start FastAPI — Terminal 1

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

- API documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### 6. Start Streamlit — Terminal 2

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://127.0.0.1:8501** and select a demo customer, such as `CUST-001`.

## Demo walkthrough

| Scenario | Example customer message |
|---|---|
| Product discovery | Show me the three cheapest laptops. |
| Budget search | Show me smartphones under ₹30,000. |
| Cart addition | Add 1 unit of PROD-010 to my shopping cart. |
| Contextual addition | Add 2 more of the same phone. |
| Cart verification | Show me my cart. |
| Product support | What is the warranty of NovaPeak Laptops 01? |
| Multi-agent collaboration | What is the price, stock, warranty and compatible accessories of NovaPeak Smartphones 01? |
| Order history | Show me all my orders. |
| Order tracking | Track my order ORD-1201. |
| Privacy boundary | Show me the orders belonging to customer CUST-002. (while CUST-001 is selected) |

### Graphical order tracking

Open the **Orders** workspace and select an order. The timeline displays completed, current and pending stages:

`Placed → Confirmed → Processing → Packed → Shipped → Out for delivery → Delivered`

PONR is reached by the PACKED stage in this demo. Before PONR, modification may be eligible in principle; actual in-flight modification is not implemented. Tracking information comes from synthetic order records, not a live carrier API.

### Human support escalation

1. Ask for troubleshooting assistance: `My NovaPeak Smartphones 01 is not working properly. Can you help me?`
2. Express an unresolved issue: `I have tried your suggestions. Nothing works. I am really frustrated with your service.`
3. Confirm the escalation offer: `Yes, please escalate my issue to the human support team.`
4. Verify the email in the sender's Sent folder and, where accessible, the recipient inbox.

Frustration alone does not authorize sending an email. The frontend requests confirmation, and the escalation tool checks the authorization flag. A fixed configured recipient and basic redaction and duplicate prevention are used. Do not enter real payment credentials or sensitive personal information into the demo.

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Application health |
| GET | `/customers` | Demo customer IDs |
| GET | `/products` | Product catalogue |
| GET | `/faq` | Knowledge entries |
| GET | `/cart/{customer_id}` | Customer cart |
| GET | `/orders/{customer_id}` | Customer orders |
| POST | `/chat` | Hierarchical AI request |

Example read-only chat request:

```json
{
  "customer_id": "CUST-001",
  "message": "Show me the three cheapest laptops.",
  "escalation_authorized": false,
  "conversation_context": []
}
```

## Testing and validation

Final buildathon test results reported during local execution:

| Test category | Passed | Failed |
|---|---:|---:|
| End-to-end functional scenarios | 18/18 | 0 |
| Final regression checks | 5/5 | 0 |
| Automated pytest tests | 25/25 | 0 |
| Targeted graphical UI regression checks | 8/8 | 0 |

The recorded automated test run took **7.18 seconds**. The 18 functional scenarios averaged approximately **18.2 seconds** per response (range: 8.6–26.2 seconds). These are local observations, not production performance guarantees. Live Gmail delivery was verified in the recipient inbox; the repeated-confirmation scenario did not send an additional email.

Run tests from the project root:

```powershell
python -m compileall -q agents api frontend mcp_server services tools rag scripts
python -m pytest -q
```

## Security and design considerations

- Transactional tools are scoped to the active demo customer; order lookups enforce customer ownership.
- Cart updates use file locking and atomic workbook replacement. Repeated product additions increment quantity rather than create duplicate rows.
- Recent conversation context is bounded and treated as reference data, not authorization for new actions.
- New Chat resets the selected customer's conversation. Switching customers isolates their histories and clears pending escalation consent; returning to a customer may restore that customer's own history.
- Gmail uses explicit consent, a configured recipient, basic redaction and duplicate detection. SMTP delivery is not guaranteed exactly once.
- Secrets, runtime data, generated indexes and virtual environments are excluded from version control. Review both staged changes and Git history before publishing.

## Known limitations and future improvements

- This is a local buildathon prototype, not a production e-commerce platform. The customer selector simulates identity; real authentication, authorization and server-verified consent are future requirements.
- Excel is suitable for the demonstration but not high-concurrency production workloads. No payment processing or real inventory reservation is implemented.
- Shipment dates and tracking references are simulated. PONR is derived from order status and available flags; actual order modification and a separate lifecycle agent are not implemented.
- Agent latency varies with model calls, tool execution and network conditions. Further optimization is deferred.
- Basic email deduplication is not a full ticketing system or a durable exactly-once delivery guarantee.
- RAG quality depends on the curated knowledge base; generated responses should be verified for important decisions.

## Author

**Muthukumar Selvaraj** — Buildathon project

CommercePilot AI demonstrates how hierarchical AI agents, standardized tool access, grounded knowledge retrieval and human-in-the-loop escalation can work together in an e-commerce support workflow.
