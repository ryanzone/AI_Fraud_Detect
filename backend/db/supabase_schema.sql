-- 1. Enable pgvector extension for AI-powered similarity searches
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Table for UPI Transactional Data (Track 1 Objective)
-- This allows us to perform both relational (SQL) and vector comparisons.
CREATE TABLE IF NOT EXISTS upi_transactions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMPTZ DEFAULT now(),
    upi_id TEXT NOT NULL,           -- The sender's UPI ID (e.g., ryan@okaxis)
    recipient_id TEXT NOT NULL,     -- The receiver's UPI ID
    amount DECIMAL(10, 2),          -- Amount for anomaly detection tracking
    transaction_remark TEXT,        -- The 'text' part of the fraud (e.g., "Account Locked")
    risk_score FLOAT,               -- Your model's prediction (0-1)
    is_fraud BOOLEAN DEFAULT FALSE,
    -- Store the vector embedding of the 'transaction_remark' or overall pattern
    -- 384 is the typical output dimension for models like DistilBERT/MiniLM
    pattern_embedding vector(384)   
);

-- 3. Table for Media & Document Metadata (Track 2 Objective)
-- Links the visual evidence to the investigation.
CREATE TABLE IF NOT EXISTS media_metadata (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMPTZ DEFAULT now(),
    media_url TEXT,                 -- URL to the file in Supabase Storage
    media_type TEXT,                -- 'video' for Deepfake or 'image' for Document
    authenticity_score FLOAT,       -- Your Vision Model's output
    forensic_details JSONB,         -- Stores the "Explainable AI" markers (XAI)
    related_upi_id TEXT REFERENCES upi_transactions(upi_id) ON DELETE SET NULL,
    -- Embedding vector for visual patterns or OCR text results
    media_embedding vector(384)
);

-- 4. Vector Search Function (RAG)
-- This function allows the Agent to search for "Known Fraud Patterns" efficiently.
CREATE OR REPLACE FUNCTION match_fraud_patterns (
  query_embedding vector(384),
  match_threshold float,
  match_count int
)
RETURNS TABLE (
  id UUID,
  upi_id TEXT,
  transaction_remark TEXT,
  risk_score FLOAT,
  similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    upi_transactions.id,
    upi_transactions.upi_id,
    upi_transactions.transaction_remark,
    upi_transactions.risk_score,
    1 - (upi_transactions.pattern_embedding <=> query_embedding) AS similarity
  FROM upi_transactions
  WHERE 1 - (upi_transactions.pattern_embedding <=> query_embedding) > match_threshold
  ORDER BY similarity DESC
  LIMIT match_count;
END;
$$;
