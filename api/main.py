"""
CommercePilot AI - FastAPI Backend

REST API integration layer for the hierarchical
CrewAI multi-agent ecommerce support application.
"""

import logging
import re
import threading
import time

from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
)


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


from agents.commerce_crew import (
    CommerceCrew,
    MAX_CONTEXT_MESSAGES,
    MAX_CONTEXT_MESSAGE_CHARS,
    MAX_CONTEXT_TOTAL_CHARS,
)
from services.runtime_service import initialize_runtime_data
from services.excel_service import ExcelService
from services.cart_service import CartService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("commercepilot.api")


# ============================================================
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="CommercePilot AI",
    description=(
        "Hierarchical multi-agent ecommerce support API "
        "powered by CrewAI, native MCP, Excel, "
        "FAISS RAG and Gmail escalation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# Serialize AI executions for the local demo.
# This reduces concurrent mutations and email submissions.

execution_lock = threading.Lock()


# Initialize runtime data without overwriting existing files.

DATA_DIR = initialize_runtime_data()

excel_service = ExcelService(DATA_DIR)

cart_service = CartService(excel_service)


# ============================================================
# 3. REQUEST AND RESPONSE MODELS
# ============================================================

class ConversationMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: StrictStr = Field(
        min_length=1,
        max_length=MAX_CONTEXT_MESSAGE_CHARS,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Conversation message cannot be empty.")
        return value


class ChatRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(
        ...,
        min_length=1,
        max_length=20,
        examples=["CUST-001"],
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        examples=["Show my current shopping cart."],
    )

    escalation_authorized: StrictBool = Field(
        default=False,
        description=(
            "Explicit escalation consent for this demo request."
        ),
    )

    conversation_context: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=MAX_CONTEXT_MESSAGES,
        description="Recent conversation history; reference data only.",
    )

    @field_validator("conversation_context")
    @classmethod
    def validate_context(cls, value: list[ConversationMessage]):
        if sum(len(item.content) for item in value) > MAX_CONTEXT_TOTAL_CHARS:
            raise ValueError("Conversation context exceeds total character limit.")
        return value

    @field_validator("customer_id")
    @classmethod
    def validate_customer_id(cls, value: str) -> str:

        value = value.strip().upper()

        if not re.fullmatch(r"CUST-\d{3}", value):
            raise ValueError("Invalid customer ID format.")

        return value

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Customer message cannot be empty.")

        return value


class ChatResponse(BaseModel):

    success: bool

    customer_id: str

    answer: str

    process: str

    execution_time_seconds: float


class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    orchestration: str

    storage: str

    mode: str


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_customer_ids() -> list[str]:

    records = excel_service.read_records("customers.xlsx")

    customer_ids = sorted(
        {
            str(record["customer_id"]).strip().upper()
            for record in records
        }
    )

    return customer_ids


def validate_existing_customer(customer_id: str) -> str:

    customer_id = customer_id.strip().upper()

    if not re.fullmatch(r"CUST-\d{3}", customer_id):

        raise HTTPException(
            status_code=400,
            detail="Invalid customer ID format.",
        )

    try:

        customer_ids = get_customer_ids()

    except Exception as exc:

        logger.error(
            "Customer validation failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to validate customer.",
        ) from None

    if customer_id not in customer_ids:

        raise HTTPException(
            status_code=404,
            detail="Customer does not exist.",
        )

    return customer_id


# ============================================================
# 5. ROOT ENDPOINT
# ============================================================

@app.get("/", tags=["Application"])
def root() -> dict[str, Any]:

    return {
        "application": "CommercePilot AI",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
        "health": "/health",
        "mode": "local_demo",
    }


# ============================================================
# 6. HEALTH CHECK ENDPOINT
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Application"],
)
def health_check() -> HealthResponse:

    return HealthResponse(
        status="healthy",
        application="CommercePilot AI",
        version="1.0.0",
        orchestration="CrewAI hierarchical",
        storage="Excel",
        mode="local_demo",
    )


# ============================================================
# 7. CUSTOMER ENDPOINT
# ============================================================

@app.get("/customers", tags=["Customers"])
def list_customers() -> dict[str, Any]:

    try:

        customer_ids = get_customer_ids()

        return {
            "success": True,
            "total_customers": len(customer_ids),
            "customers": customer_ids,
        }

    except Exception as exc:

        logger.error(
            "Customer retrieval failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve customers.",
        ) from None


# ============================================================
# 8. SHOPPING CART ENDPOINT
# ============================================================

@app.get(
    "/cart/{customer_id}",
    tags=["Shopping Cart"],
)
def get_cart(customer_id: str) -> dict[str, Any]:

    customer_id = validate_existing_customer(customer_id)

    try:

        result = cart_service.get_cart(customer_id)

    except Exception as exc:

        logger.error(
            "Cart retrieval failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve shopping cart.",
        ) from None

    if not result.get("success"):

        raise HTTPException(
            status_code=500,
            detail="Shopping cart retrieval was unsuccessful.",
        )

    return result


# ============================================================
# 9. HIERARCHICAL AI CHAT ENDPOINT
# ============================================================

@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["AI Chat"],
)
def chat(request: ChatRequest) -> ChatResponse:

    customer_id = validate_existing_customer(
        request.customer_id
    )

    # Reject overlapping AI executions rather than queueing
    # potentially repeated cart or email operations.

    if not execution_lock.acquire(blocking=False):

        raise HTTPException(
            status_code=409,
            detail=(
                "Another AI request is currently processing. "
                "Wait for it to finish before submitting "
                "a new request."
            ),
        )

    start_time = time.perf_counter()

    try:

        logger.info(
            "AI request started | customer=%s | "
            "escalation_authorized=%s",
            customer_id,
            request.escalation_authorized,
        )

        # Reuse the existing, tested CommerceCrew engine.

        commerce_crew = CommerceCrew(verbose=False)

        result = commerce_crew.run(
            customer_id=customer_id,
            message=request.message,
            escalation_authorized=(
                request.escalation_authorized
            ),
            conversation_context=[
                item.model_dump()
                for item in request.conversation_context
            ],
        )

        if not result.get("success"):

            raise RuntimeError(
                "CommerceCrew execution unsuccessful."
            )

        answer = result.get("answer")

        if not isinstance(answer, str) or not answer.strip():

            raise RuntimeError(
                "CommerceCrew returned an empty answer."
            )

        execution_time = round(
            time.perf_counter() - start_time,
            2,
        )

        logger.info(
            "AI request completed | customer=%s | "
            "duration=%.2fs",
            customer_id,
            execution_time,
        )

        return ChatResponse(
            success=True,
            customer_id=customer_id,
            answer=answer,
            process=result.get("process", "hierarchical"),
            execution_time_seconds=execution_time,
        )

    except Exception as exc:

        # Log only the exception type.
        # Do not expose credentials or internal error details.

        logger.error(
            "AI request failed | customer=%s | error=%s",
            customer_id,
            type(exc).__name__,
        )

        # Never automatically retry a request that may
        # already have modified the cart or sent an email.

        raise HTTPException(
            status_code=500,
            detail=(
                "AI request could not be completed. "
                "If your request involved a cart change "
                "or email escalation, verify its status "
                "before retrying."
            ),
        ) from None

    finally:

        execution_lock.release()


# Read-only dashboard endpoints; transactional actions remain in /chat.
@app.get('/products', tags=['Catalogue'])
def dashboard_products():
    try:
        fields = ('product_id', 'name', 'brand', 'category', 'price', 'stock', 'warranty_months')
        products = [{k: r[k] for k in fields} for r in excel_service.read_records('products.xlsx')]
        products.sort(key=lambda r: float(r['price']))
        return {'success': True, 'products': products, 'total_matches': len(products)}
    except Exception:
        raise HTTPException(500, 'Unable to retrieve catalogue.') from None


@app.get('/faq', tags=['Support'])
def dashboard_faq():
    import json
    try:
        chunks = json.loads((ROOT / 'rag' / 'index' / 'chunks.json').read_text(encoding='utf-8'))
        if not isinstance(chunks, list):
            raise ValueError('Unexpected knowledge index format')
        fields = ('chunk_id', 'document_type', 'product_id', 'product_name', 'category', 'question', 'text', 'source')
        items = [{k: r.get(k, '') for k in fields} for r in chunks if isinstance(r, dict) and r.get('text')]
        return {'success': True, 'items': items, 'total': len(items)}
    except Exception:
        raise HTTPException(503, 'FAQ index unavailable. Verify the generated RAG index.') from None


@app.get('/orders/{customer_id}', tags=['Orders'])
def dashboard_orders(customer_id: str):
    customer_id = validate_existing_customer(customer_id)
    try:
        items = []
        for r in excel_service.read_records('orders.xlsx'):
            if str(r['customer_id']).strip().upper() != customer_id:
                continue
            status = str(r['status']).strip().upper()
            flag = str(r.get('ponr_reached', '')).strip().lower()
            # Fail closed for unknown flags or statuses. PACKED is already past PONR.
            eligible = status in {'PLACED', 'CONFIRMED', 'PROCESSING'} and flag in {'false', '0'}
            fields = ('order_id', 'product_id', 'quantity', 'total_amount', 'status', 'order_date', 'expected_delivery', 'tracking_number')
            item = {k: r.get(k) for k in fields}
            item['ponr_reached'] = flag in {'true', '1'} or status in {'PACKED', 'SHIPPED', 'OUT_FOR_DELIVERY', 'DELIVERED'}
            item['modification_eligible'] = eligible
            items.append(item)
        return {'success': True, 'orders': items, 'total': len(items)}
    except Exception:
        raise HTTPException(500, 'Unable to retrieve orders.') from None
