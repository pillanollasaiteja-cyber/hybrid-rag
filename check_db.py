from qdrant_client import QdrantClient

client = QdrantClient(path="./qdrant_db")

print(client.get_collections())

client.close()