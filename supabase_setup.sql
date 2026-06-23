-- ============================================================
-- Run this once in the Supabase SQL editor.
-- If you already ran a previous version, drop and recreate:
--   drop table if exists documents;
--   drop function if exists match_documents;
-- ============================================================

-- 1. Enable required extensions
create extension if not exists vector;
create extension if not exists "uuid-ossp";

-- 2. Conversation memory table (unchanged)
create table if not exists conversation_history (
    id          bigserial    primary key,
    session_id  text         not null,
    role        text         not null check (role in ('human', 'ai')),
    content     text         not null,
    created_at  timestamptz  not null default now()
);
create index if not exists idx_conversation_history_session
    on conversation_history (session_id, created_at);

-- 3. Vector store table
--    id must be UUID — LangChain's SupabaseVectorStore generates UUIDs
--    embedding dimension = 768 (paraphrase-multilingual-mpnet-base-v2)
create table if not exists documents (
    id        uuid primary key default uuid_generate_v4(),
    content   text    not null,
    metadata  jsonb   not null default '{}',
    embedding vector(768)
);
create index if not exists idx_documents_embedding
    on documents using hnsw (embedding vector_cosine_ops);

-- 4. Match function required by LangChain's SupabaseVectorStore
create or replace function match_documents (
    query_embedding   vector(768),
    match_count       int     default 10,
    filter            jsonb   default '{}'
)
returns table (
    id          uuid,
    content     text,
    metadata    jsonb,
    similarity  float
)
language plpgsql
as $$
begin
    return query
    select
        d.id,
        d.content,
        d.metadata,
        1 - (d.embedding <=> query_embedding) as similarity
    from documents d
    where d.metadata @> filter
    order by d.embedding <=> query_embedding
    limit match_count;
end;
$$;

-- 5. Indexing progress tracker (enables reliable resume if interrupted)
create table if not exists indexing_progress (
    key         text primary key,
    next_chunk  int  not null default 0,
    updated_at  timestamptz not null default now()
);