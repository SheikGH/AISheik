# AI eCommerce System Architecture

## Frontend
Customer-facing eCommerce website and chatbot.

## Backend API
Authentication, products, cart, orders, payments, and customer operations.

## RAG Pipeline
1. Read documents.
2. Extract content.
3. Split into chunks.
4. Generate embeddings.
5. Store embeddings.
6. Retrieve relevant chunks.

## Vector Database
Stores embeddings and metadata.

## LLM
Uses retrieved knowledge and authorized API results.

## Data Sources
Static: FAQs, policies, application documentation.
Dynamic: Products, inventory, orders, payments, customers.

Use RAG for static knowledge and APIs for real-time data.
