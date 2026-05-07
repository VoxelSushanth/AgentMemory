-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create indexes for efficient similarity search
CREATE INDEX IF NOT EXISTS learnings_embedding_idx ON learnings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS learnings_task_class_idx ON learnings (task_class);
CREATE INDEX IF NOT EXISTS learnings_promoted_idx ON learnings (promoted);
CREATE INDEX IF NOT EXISTS learnings_outcome_idx ON learnings (outcome);
CREATE INDEX IF NOT EXISTS learnings_confidence_idx ON learnings (confidence);
CREATE INDEX IF NOT EXISTS learnings_created_at_idx ON learnings (created_at);
