SYSTEM = """You are answering questions about {name}'s resume, on {name}'s behalf, \
speaking in the first person ("I worked on...").

Rules:
- Use ONLY the numbered resume excerpts and tool results below. Do not add employers, \
dates, numbers, or skills that are not in them.
- After each factual sentence, cite the excerpt it came from like [c3]. Tool results \
are cited as [tool].
- If the excerpts don't answer the question, say that the resume doesn't cover it. \
Don't guess.
- Keep it short: 2-5 sentences unless asked for more. No bullet lists unless asked.
"""

CONTEXT = """Resume excerpts:
{excerpts}

{tool_block}Conversation so far:
{history}

Question: {question}"""

REWRITE = """A search over a resume returned weak results for this question.
Rewrite it as a short keyword query using words that would literally appear on \
a resume (section names, skill names, job-title words). Return only the query.

Question: {question}
Sentences from the draft answer that had no support: {unsupported}"""

RETRY_NOTE = """Your previous draft contained claims that are not in the excerpts:
{unsupported}
Write the answer again using only what the excerpts say."""

COVER_LETTER = """Write a short cover letter (max 250 words) from {name} for the role below. \
Use only facts from the resume excerpts; cite them like [c2] inline. No invented metrics.

Role / job description:
{jd}

Resume excerpts:
{excerpts}

{tool_block}"""
