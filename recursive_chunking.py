from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_core.documents import Document

text = """
Kafka Architecture

Kafka is a distributed event streaming platform.

Topics:
Kafka topics store messages.

Partitions:
Topics are divided into partitions.
Each partition maintains an ordered log.

Consumer Groups:
Consumer groups distribute message processing.
"""

document = Document(
    page_content=text,
    metadata={
        "source": "kafka_architecture.txt",
        "category": "kafka"
    }
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ],
    add_start_index=True
)

chunks = splitter.split_documents([document])

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}")
    print(chunk.page_content)
    print(chunk.metadata)
