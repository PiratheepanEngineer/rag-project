from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

text = """
Employees receive 20 days of annual leave.

Employees receive 10 days of sick leave.

Annual leave must be approved by
the reporting manager.

Employees can carry forward
a maximum of 5 leave days.
"""

document = Document(
    page_content=text,
    metadata={"source": "hr_policy.txt",
              "Page": 1}
)

splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    length_function=len
)

chunks = splitter.split_documents([document])

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print(chunk.page_content)
    print(chunk.metadata)
