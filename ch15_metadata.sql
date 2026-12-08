CREATE TABLE documents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  filename TEXT NOT NULL,
  content TEXT NOT NULL,
  department TEXT,  -- 'engineering', 'legal', 'marketing'
  document_type TEXT,  -- 'contract', 'memo', 'report'
  created_date DATE,
  author_id UUID,
  security_level TEXT  -- 'public', 'internal', 'confidential'
);

CREATE INDEX ON documents(department);
CREATE INDEX ON documents(document_type);
CREATE INDEX ON documents(created_date);

-- finds relevant engineering documents from last 90 days
SELECT
    de.chunk_text,
    d.filename,
    d.created_date,
    de.embedding <=> $1::vector AS distance
FROM document_chunks de
JOIN documents d ON d.id = de.document_id
WHERE
    d.department = 'engineering'
    AND d.created_date >= CURRENT_DATE - INTERVAL '90 days'
    AND d.security_level IN ('public', 'internal')
ORDER BY de.embedding <=> $1::vector
LIMIT 10;
